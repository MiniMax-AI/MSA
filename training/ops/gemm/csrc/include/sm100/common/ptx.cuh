#pragma once

// Inline-PTX wrappers of the die-aware GEMM kernels: the instructions that CUDA C++ does not expose
// and the encoders of the tcgen05 descriptors. The PTX ISA is the authority on every instruction;
// where CUTLASS has the same wrapper, its public file is named.
//
// Concepts used throughout:
//   - Cluster. The kernels run as clusters of two CTAs. Every tcgen05 instruction uses
//   .cta_group::2 (the PTX ISA requires one value per kernel): an MMA covers the Tensor Memory
//     (TMEM) of both CTAs and reads half of each operand from the shared memory of each CTA. The
//     CTA whose %cluster_ctarank is 0 issues the MMAs.
//   - mbarrier. Completion of asynchronous work (TMA loads, MMAs) and hand-over between warps go
//     through mbarrier objects in shared memory. A barrier is named by its 32-bit shared-memory
//     address. A waiter names the phase it waits for by that phase's parity (0 or 1), so every user
//     of a barrier keeps count of its phases.
//   - TMA. cp.async.bulk.tensor moves a box between global and shared memory under a tensor map
//     that the host encodes with cuTensorMapEncodeTiled and passes to the kernel by value.
//   - Addresses. Arguments named *_addr, *_smem or smem_* are 32-bit shared-memory addresses as
//     __cvta_generic_to_shared returns them. `taddr` arguments are TMEM addresses: lane (row) index
//     in bits 31..16, column index in bits 15..0.

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "sm100/common/config.hpp"

namespace minimax::training::ops::gemm::sm100 {

// ---- PTX wrappers: leader election and thread identity
// elect.sync with a full member mask: returns 1 in exactly one lane of the warp (the same lane on
// every call) and 0 in the others. All 32 lanes must execute the call together; the instruction
// waits for all of them.
__device__ __forceinline__ uint32_t elect_sync() {
  uint32_t pred = 0;
  asm volatile("{\n\t"
               ".reg .pred %%px;\n\t"
               "elect.sync _|%%px, %1;\n\t"
               "@%%px mov.s32 %0, 1;\n\t"
               "}"
               : "+r"(pred)
               : "r"(0xFFFFFFFF));
  return pred;
}

// Reads %cluster_ctarank: the rank of this CTA within its cluster, 0 or 1 in this kernel.
__device__ __forceinline__ int cluster_ctarank() {
  int cta_rank;
  asm volatile("mov.b32 %0, %%cluster_ctarank;" : "=r"(cta_rank));
  return cta_rank;
}

// Reads %smid, the id of the SM the thread is running on: a value in [0, %nsmid), not necessarily
// contiguous, and only a sample, because the PTX ISA allows a thread to continue on another SM
// after preemption. The kernel reads it once per thread to look up the die of its CTA, which only
// decides which die's work list the cluster claims from first.
__device__ __forceinline__ uint32_t smid() {
  uint32_t v;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(v));
  return v;
}

// ---- PTX wrappers: mbarrier
// An mbarrier is a 64-bit object in shared memory, aligned to 8 bytes. A phase completes when its
// pending arrival count and its pending transaction byte count are both zero; the next phase starts
// with the arrival count restored. A waiter must name the parity of the current phase or of the
// phase just before it (PTX ISA, mbarrier.try_wait).
//
// mbarrier.init: the barrier at shared address `mbar_addr` starts in phase 0 and expects `count`
// arrivals per phase (1 .. 2^20 - 1). One thread initialises each barrier once; before the peer CTA
// or an asynchronous operation signals it, that thread executes
// fence_mbarrier_init_release_cluster() and the cluster passes cluster_sync_all().
__device__ __forceinline__ void mbarrier_init(int mbar_addr, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(mbar_addr), "r"(count) : "memory");
}

// Blocks until the phase with parity `phase` (0 or 1) of the barrier at shared address `mbar_addr`
// of this CTA is complete. mbarrier.try_wait.parity is repeated until it succeeds, so a missing
// arrival blocks forever. tcgen05 instructions that depend on the wait need
// tcgen05_fence_after_thread_sync() first. The { } block keeps the predicate register and the
// labels local, so the wrapper can be inlined any number of times.
__device__ __forceinline__ void mbarrier_wait(int mbar_addr, int phase) {
  uint32_t ticks = 0x989680; // suspend-time hint in nanoseconds (10 ms)
  asm volatile("{\n\t"
               ".reg .pred P1;\n\t"
               "LAB_WAIT:\n\t"
               "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%0], %1, %2;\n\t"
               "@P1 bra.uni DONE;\n\t"
               "bra.uni LAB_WAIT;\n\t"
               "DONE:\n\t"
               "}" ::"r"(mbar_addr),
               "r"(phase), "r"(ticks)
               : "memory");
}

// The same wait without a suspend-time hint: the waiter is woken sooner after the phase completes.
// Used by the TMA producer and the MMA issuer, whose waits are on the critical path of the tensor
// pipe.
__device__ __forceinline__ void mbarrier_wait_fast(int mbar_addr, int phase) {
  asm volatile("{\n\t"
               ".reg .pred P1;\n\t"
               "LAB_WAIT:\n\t"
               "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%0], %1;\n\t"
               "@P1 bra.uni DONE;\n\t"
               "bra.uni LAB_WAIT;\n\t"
               "DONE:\n\t"
               "}" ::"r"(mbar_addr),
               "r"(phase)
               : "memory");
}

// fence.mbarrier_init.release.cluster: makes the mbarrier.init operations this thread has executed
// so far visible to the whole cluster. Called by the initialising thread after its last
// mbarrier_init and before cluster_sync_all().
__device__ __forceinline__ void fence_mbarrier_init_release_cluster() {
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

// mbarrier.arrive.expect_tx with .shared::cluster addressing: adds `bytes` to the pending
// transaction count of the barrier at `mbar_addr` and counts one arrival. The kernel passes its
// barrier address ANDed with kPeerBitMask (the barrier in the CTA of rank 0). `bytes` = the bytes
// of the TMA loads this thread directed at the barrier for this phase; they may already be in
// flight, because the phase cannot complete before this arrival and the PTX ISA allows a negative
// transaction count meanwhile.
__device__ __forceinline__ void mbarrier_arrive_expect_tx_cluster(int mbar_addr, int bytes) {
  asm volatile(
      "mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [%0], %1;" ::"r"(mbar_addr),
      "r"(bytes)
      : "memory");
}

// mbarrier.arrive with .shared::cluster addressing: one arrival, no transaction bytes; `mbar_addr`
// as above. One call per expected arrival and phase. CUTLASS: umma_arrive_2x1SM_sm0 in
// cutlass/arch/barrier.h.
__device__ __forceinline__ void mbarrier_arrive_remote(int mbar_addr) {
  asm volatile("mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];" ::"r"(mbar_addr)
               : "memory");
}

// ---- PTX wrappers: TMA load into shared memory
// A TMA load copies one box of a tensor from global to shared memory asynchronously. When the copy
// is done, its byte count is subtracted from the pending transaction count of an mbarrier, on which
// the readers of the box wait.
//
// cp.async.bulk.tensor.2d in the form for 2-CTA clusters. `smem_int_ptr`: destination in this CTA,
// 16-byte aligned; the kernel passes ring slots on 1024-byte boundaries so that the swizzle of the
// tensor map matches the MMA descriptors. `desc_ptr`: the tensor map. `crd0`, `crd1`: start of the
// box, crd0 along the first dimension of the map; elements outside the tensor are filled as the map
// specifies. `smem_int_mbar`: the completion barrier, in this CTA or its peer (.cta_group::2); the
// kernel passes the address ANDed with kPeerBitMask. `cache_hint`: an L2_EVICT_* policy. Issued by
// one thread once the slot is free; that thread announces the bytes with
// mbarrier_arrive_expect_tx_cluster. CUTLASS: SM100_TMA_2SM_LOAD_2D in
// cute/arch/copy_sm100_tma.hpp.
__device__ __forceinline__ void tma_2d_2sm(uint32_t smem_int_ptr, const CUtensorMap *desc_ptr,
                                           int32_t crd0, int32_t crd1, uint32_t smem_int_mbar,
                                           uint64_t cache_hint) {
  uint64_t gmem_int_desc = reinterpret_cast<uint64_t>(desc_ptr);
  asm volatile("cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global.mbarrier::complete_tx::"
               "bytes.L2::cache_hint"
               " [%0], [%1, {%3, %4}], [%2], %5;"
               :
               : "r"(smem_int_ptr), "l"(gmem_int_desc), "r"(smem_int_mbar), "r"(crd0), "r"(crd1),
                 "l"(cache_hint)
               : "memory");
}

// The same load with a three-dimensional tensor map and coordinates `crd0`, `crd1`, `crd2`. The
// kernel uses it for MN-major operands that the host describes as 64 elements x rows x blocks of 64
// columns: one box of 2 blocks delivers what two 2-D boxes of 64 x 64 elements deliver, the second
// block 8,192 bytes after the first; one box of 4 blocks delivers four.
__device__ __forceinline__ void tma_3d_2sm(uint32_t smem_int_ptr, const CUtensorMap *desc_ptr,
                                           int32_t crd0, int32_t crd1, int32_t crd2,
                                           uint32_t smem_int_mbar, uint64_t cache_hint) {
  uint64_t gmem_int_desc = reinterpret_cast<uint64_t>(desc_ptr);
  asm volatile("cp.async.bulk.tensor.3d.cta_group::2.shared::cluster.global.mbarrier::complete_tx::"
               "bytes.L2::cache_hint"
               " [%0], [%1, {%3, %4, %5}], [%2], %6;"
               :
               : "r"(smem_int_ptr), "l"(gmem_int_desc), "r"(smem_int_mbar), "r"(crd0), "r"(crd1),
                 "r"(crd2), "l"(cache_hint)
               : "memory");
}

// The 3-D load multicast to the CTAs of `cta_mask` (same shared-memory offset in each). With
// .cta_group::2 the completion of every destination's copy is signalled on the barrier at
// `smem_int_mbar` in the CTA of that address's rank parity within the destination's pair (PTX ISA,
// cp.async.bulk.tensor), i.e. on rank 0's barrier when the address is ANDed with kPeerBitMask: the
// bytes of both copies count there.
__device__ __forceinline__ void tma_3d_2sm_mc(uint32_t smem_int_ptr, const CUtensorMap *desc_ptr,
                                              int32_t crd0, int32_t crd1, int32_t crd2,
                                              uint32_t smem_int_mbar, uint16_t cta_mask,
                                              uint64_t cache_hint) {
  uint64_t gmem_int_desc = reinterpret_cast<uint64_t>(desc_ptr);
  asm volatile("cp.async.bulk.tensor.3d.cta_group::2.shared::cluster.global.mbarrier::complete_tx::"
               "bytes.multicast::cluster.L2::cache_hint"
               " [%0], [%1, {%3, %4, %5}], [%2], %6, %7;"
               :
               : "r"(smem_int_ptr), "l"(gmem_int_desc), "r"(smem_int_mbar), "r"(crd0), "r"(crd1),
                 "r"(crd2), "h"(cta_mask), "l"(cache_hint)
               : "memory");
}

// The same load with a four-dimensional tensor map and coordinates `crd0` .. `crd3`. The die-split
// NVFP4 expert dgrad describes its die-placed weight slots as 64 elements x 64 rows x blocks of 64
// columns x slots: a box of 1, 2 or 4 blocks of one slot lands in shared memory as the 3-D boxes
// above do.
__device__ __forceinline__ void tma_4d_2sm(uint32_t smem_int_ptr, const CUtensorMap *desc_ptr,
                                           int32_t crd0, int32_t crd1, int32_t crd2, int32_t crd3,
                                           uint32_t smem_int_mbar, uint64_t cache_hint) {
  uint64_t gmem_int_desc = reinterpret_cast<uint64_t>(desc_ptr);
  asm volatile("cp.async.bulk.tensor.4d.cta_group::2.shared::cluster.global.mbarrier::complete_tx::"
               "bytes.L2::cache_hint"
               " [%0], [%1, {%3, %4, %5, %6}], [%2], %7;"
               :
               : "r"(smem_int_ptr), "l"(gmem_int_desc), "r"(smem_int_mbar), "r"(crd0), "r"(crd1),
                 "r"(crd2), "r"(crd3), "l"(cache_hint)
               : "memory");
}

// ---- PTX wrappers: TMA store and reduce-add from shared memory
// The two functions below send one box from shared address `smem_int_ptr` of this CTA (16-byte
// aligned) to the tensor described by *desc_ptr, at tensor coordinates `crd0`, `crd1`. Element
// type, box size and swizzle come from the tensor map. A box may extend beyond the tensor: the
// kernel relies on TMA writing only the elements inside it. The operations are asynchronous and
// tracked per issuing thread: (1) every thread that wrote part of the source buffer executes
// fence_proxy_async_shared_cta(); (2) one thread issues the operation and then bulk_commit_group();
// (3) the same thread calls bulk_wait_group_read<0>() before the buffer is written again, and
// bulk_wait_group_all() before the kernel ends.
//
// cp.async.bulk.tensor.2d, shared to global memory, with an L2 cache policy `cache_hint`
// (L2_EVICT_*): copies the box to the tensor. The policy is a hint for the lines written; it does
// not change the bytes. CUTLASS: SM90_TMA_STORE_2D in cute/arch/copy_sm90_tma.hpp is the same
// instruction without the policy operand.
__device__ __forceinline__ void tma_store_2d_hint(const CUtensorMap *desc_ptr,
                                                  uint32_t smem_int_ptr, int32_t crd0, int32_t crd1,
                                                  uint64_t cache_hint) {
  uint64_t gmem_int_desc = reinterpret_cast<uint64_t>(desc_ptr);
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group.L2::cache_hint [%0, {%2, "
               "%3}], [%1], %4;"
               :
               : "l"(gmem_int_desc), "r"(smem_int_ptr), "r"(crd0), "r"(crd1), "l"(cache_hint)
               : "memory");
}

// cp.reduce.async.bulk.tensor.2d with .add, shared to global memory, with an L2 cache policy
// `cache_hint` (L2_EVICT_*) for the lines it updates: adds every element of the box to the
// corresponding element of the tensor, in the element type of the tensor map (the kernel: FLOAT32,
// i.e. fp32 additions). Each element update is an individual reduction with relaxed, GPU-scope
// ordering (PTX ISA): updates of one element issued by several CTAs all take effect, in no fixed
// order. CUTLASS: SM90_TMA_REDUCE_ADD_2D in cute/arch/copy_sm90_tma.hpp is the same instruction
// without the policy operand.
__device__ __forceinline__ void tma_reduce_add_2d_hint(const CUtensorMap *desc_ptr,
                                                       uint32_t smem_int_ptr, int32_t crd0,
                                                       int32_t crd1, uint64_t cache_hint) {
  uint64_t gmem_int_desc = reinterpret_cast<uint64_t>(desc_ptr);
  asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.bulk_group.L2::cache_hint "
               "[%0, {%2, %3}], [%1], %4;"
               :
               : "l"(gmem_int_desc), "r"(smem_int_ptr), "r"(crd0), "r"(crd1), "l"(cache_hint)
               : "memory");
}

// cp.async.bulk.commit_group: closes a bulk async-group that contains every store and reduce-add
// this thread has issued since its previous commit (an empty group if there is none).
__device__ __forceinline__ void bulk_commit_group() { asm volatile("cp.async.bulk.commit_group;"); }

// cp.async.bulk.wait_group.read: blocks until at most kCount of this thread's most recent groups
// are pending. With .read a group is finished once its source bytes have been read from shared
// memory (its writes to global memory may still be in flight): the condition for reusing a staging
// buffer. Called by the thread that committed the groups.
template <int kCount> __device__ __forceinline__ void bulk_wait_group_read() {
  asm volatile("cp.async.bulk.wait_group.read %0;" : : "n"(kCount) : "memory");
}

// cp.async.bulk.wait_group 0: blocks until every group this thread has committed is complete,
// including the writes to global memory. Each issuing thread calls it once before the kernel ends.
__device__ __forceinline__ void bulk_wait_group_all() {
  asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
}

// ---- PTX wrappers: cluster launch control (sm_100 and later)
// mbarrier.arrive.expect_tx on a barrier of this CTA: one arrival, `bytes` expected transaction
// bytes.
__device__ __forceinline__ void mbarrier_arrive_expect_tx_local(int mbar_addr, int bytes) {
  asm volatile(
      "{\n\t.reg .b64 st;\n\tmbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n\t}" ::"r"(
          mbar_addr),
      "r"(bytes)
      : "memory");
}
// clusterlaunchcontrol.try_cancel: asks the hardware to cancel the launch of a cluster of this grid
// that has not started; the 16-byte response is written to `resp_addr` (shared memory of this CTA,
// 16-byte aligned) and completes 16 transaction bytes on the barrier at `mbar_addr`. After a
// response that reports a failure, the CTA must not issue another request.
__device__ __forceinline__ void clc_try_cancel(int resp_addr, int mbar_addr) {
  asm volatile("clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes."
               "b128 [%0], [%1];" ::"r"(resp_addr),
               "r"(mbar_addr)
               : "memory");
}
// 1 when the response at `resp_addr` (complete: its barrier phase has been waited for) reports a
// cancelled cluster.
__device__ __forceinline__ int clc_is_canceled(int resp_addr) {
  int ok;
  asm volatile(
      "{\n\t.reg .b128 h;\n\t.reg .pred p;\n\tld.shared.b128 h, [%1];\n\t"
      "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p, h;\n\tselp.s32 %0, 1, 0, p;\n\t}"
      : "=r"(ok)
      : "r"(resp_addr)
      : "memory");
  return ok;
}

// fence.proxy.async.shared::cta: orders this thread's earlier ordinary writes to the shared memory
// of its CTA before later reads of that memory by TMA (the async proxy). Every thread that wrote
// part of a staging buffer executes it before the store or reduce-add that reads the buffer is
// issued.
__device__ __forceinline__ void fence_proxy_async_shared_cta() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

// bar.sync on CTA barrier 1 + wg with a thread count of 128: blocks until all 128 threads of
// epilogue warpgroup `wg` (0 or 1) have arrived; their earlier shared-memory writes are then
// visible to each other. Only the four warps of that warpgroup may call it, each with all of its
// lanes.
__device__ __forceinline__ void bar_sync_epilogue_wg(int wg) {
  asm volatile("bar.sync %0, 128;" ::"r"(1 + wg) : "memory");
}

// ---- PTX wrappers: cluster barrier
// barrier.cluster.arrive, then barrier.cluster.wait: blocks until every thread of both CTAs has
// arrived. The ordinary memory writes each thread made before arriving are then visible to all;
// asynchronous operations still in flight are not covered. Every thread of the cluster calls it the
// same number of times, each warp with all of its lanes (.aligned). The kernel calls it after
// start-up and before exit, so that neither CTA ends while its peer still uses what the pair
// shares.
__device__ __forceinline__ void cluster_sync_all() {
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}

// ---- PTX wrappers: tcgen05 TMEM management and fences
// tcgen05.alloc: allocates `ncols` TMEM columns (a power of two from 32 to 512) and stores the
// 32-bit TMEM address of the allocation at shared address `tmem_addr_smem`; blocks until the
// columns are available. With .cta_group::2 one warp in each CTA of the pair executes it, with all
// of its lanes and the same ncols, and the two warps allocate together. Other warps read the
// address from shared memory after the next barrier. CUTLASS: cute/arch/tmem_allocator_sm100.hpp.
__device__ __forceinline__ void tcgen05_alloc_cols(int tmem_addr_smem, int ncols) {
  asm volatile(
      "tcgen05.alloc.cta_group::%2.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(tmem_addr_smem),
      "r"(ncols), "n"(kCtaGroup)
      : "memory");
}

// tcgen05.relinquish_alloc_permit: declares that this CTA will not allocate TMEM again. Whole warp;
// no tcgen05_alloc_cols in this CTA afterwards.
__device__ __forceinline__ void tcgen05_relinquish_alloc_permit() {
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;" ::);
}

// tcgen05.dealloc: frees the `ncols` columns at TMEM address `taddr` (the values of the
// allocation). One warp in each CTA of the pair executes it with all of its lanes, after every TMEM
// access of both CTAs has finished and the CTAs have synchronised (the kernel: after its final
// cluster barrier). All allocated TMEM must be freed before the kernel exits.
__device__ __forceinline__ void tcgen05_dealloc_cols(int taddr, int ncols) {
  asm volatile("tcgen05.dealloc.cta_group::%2.sync.aligned.b32 %0, %1;" ::"r"(taddr), "r"(ncols),
               "n"(kCtaGroup));
}

// tcgen05.fence::after_thread_sync: orders the tcgen05 operations this thread issues from here on
// after the thread synchronisation it has just completed. Required between a wait that reports
// operands or an accumulator ready and the tcgen05.mma or tcgen05.ld that relies on it.
__device__ __forceinline__ void tcgen05_fence_after_thread_sync() {
  asm volatile("tcgen05.fence::after_thread_sync;");
}

// tcgen05.fence::before_thread_sync: orders the tcgen05 operations this thread has issued so far
// before its next thread synchronisation. The epilogue calls it after tcgen05_wait_ld() and before
// the mbarrier arrival that returns the accumulator half to the MMA issuer.
__device__ __forceinline__ void tcgen05_fence_before_thread_sync() {
  asm volatile("tcgen05.fence::before_thread_sync;");
}

// tcgen05.wait::ld: blocks until all tcgen05.ld operations issued by this thread have completed;
// only then do the destination registers hold the loaded values. Whole warp.
__device__ __forceinline__ void tcgen05_wait_ld() {
  asm volatile("tcgen05.wait::ld.sync.aligned;");
}

// ---- PTX wrappers: tcgen05 MMA and commit
// tcgen05.mma with kind::f16 across the CTA pair: D = A x B + D, or D = A x B when `enable_input_d`
// is 0. `taddr`: TMEM address of the first column of the fp32 accumulator D. `a_desc`, `b_desc`:
// shared-memory descriptors of A and B (make_desc_k, make_desc_mn). `i_desc`: instruction
// descriptor (make_idesc). One thread issues the MMA and it runs asynchronously. Before issuing,
// that thread waits until the operands are complete in shared memory and D is free, and executes
// tcgen05_fence_after_thread_sync(). The operands must stay unchanged until the MMA has completed,
// which the issuer reports with tcgen05_commit_multicast().
template <int kGroup = kCtaGroup>
__device__ __forceinline__ void tcgen05_mma_f16(int taddr, uint64_t a_desc, uint64_t b_desc,
                                                uint32_t i_desc, int enable_input_d) {
  asm volatile("{\n\t"
               ".reg .pred p;\n\t"
               "setp.ne.b32 p, %4, 0;\n\t"
               "tcgen05.mma.cta_group::%5.kind::f16 [%0], %1, %2, %3, p;\n\t"
               "}" ::"r"(taddr),
               "l"(a_desc), "l"(b_desc), "r"(i_desc), "r"(enable_input_d), "n"(kGroup));
}

// The same MMA with a collector hint for A (PTX ISA, tcgen05.mma .collector_usage). With kFill
// (.collector::a::fill) the tensor core reads A from shared memory and keeps it in its collector
// buffer; without kFill (.collector::a::lastuse) it may take A from that buffer, which is discarded
// afterwards. The kernel issues the two back to back with the same a_desc, for the X and the Y half
// of a k-tile. The hint does not change the result, and the A slot must still stay unchanged until
// both MMAs have completed.
template <bool kFill>
__device__ __forceinline__ void tcgen05_mma_f16_collect(int taddr, uint64_t a_desc, uint64_t b_desc,
                                                        uint32_t i_desc, int enable_input_d) {
  if constexpr (kFill) {
    asm volatile("{\n\t"
                 ".reg .pred p;\n\t"
                 "setp.ne.b32 p, %4, 0;\n\t"
                 "tcgen05.mma.cta_group::2.kind::f16.collector::a::fill [%0], %1, %2, %3, p;\n\t"
                 "}" ::"r"(taddr),
                 "l"(a_desc), "l"(b_desc), "r"(i_desc), "r"(enable_input_d));
  } else {
    asm volatile("{\n\t"
                 ".reg .pred p;\n\t"
                 "setp.ne.b32 p, %4, 0;\n\t"
                 "tcgen05.mma.cta_group::2.kind::f16.collector::a::lastuse [%0], %1, %2, %3, p;\n\t"
                 "}" ::"r"(taddr),
                 "l"(a_desc), "l"(b_desc), "r"(i_desc), "r"(enable_input_d));
  }
}

// tcgen05.commit with .mbarrier::arrive::one and .multicast::cluster: once all MMAs this thread has
// issued so far have completed, the barrier at shared address `mbar_addr` receives one arrival in
// every CTA selected by the mask (0b11: both CTAs of the pair), at the same address in each.
// `mbar_addr` is the barrier's address in this CTA, not masked with kPeerBitMask. Called by the
// thread that issued the MMAs; the commit implies tcgen05.fence::before_thread_sync (PTX ISA).
// CUTLASS: umma_arrive_multicast_2x1SM in cutlass/arch/barrier.h.
__device__ __forceinline__ void tcgen05_commit_multicast(int mbar_addr) {
  constexpr int16_t kCtaMask = (1 << kCtaGroup) - 1;
  asm volatile("tcgen05.commit.cta_group::%2.mbarrier::arrive::one.shared::cluster.multicast::"
               "cluster.b64 [%0], %1;" ::"r"(mbar_addr),
               "h"(kCtaMask), "n"(kCtaGroup)
               : "memory");
}

// ---- PTX wrappers: TMEM load
// tcgen05.ld with shape .32x32b, 64 times: every thread of the warp receives 64 consecutive 32-bit
// cells of one TMEM lane in d[0 .. 63], starting at the column in bits 15..0 of `src_addr`; thread
// t reads the lane t lanes after the lane index in bits 31..16. All 32 threads execute it with the
// same src_addr. A warp reaches only its own quarter of the 128 lanes, so the lane index must be 32
// * (warp index modulo 4). Before the load the warp waits for the accumulator and executes
// tcgen05_fence_after_thread_sync(); the registers are valid after tcgen05_wait_ld(). CUTLASS:
// SM100_TMEM_LOAD_32dp32b64x in cute/arch/copy_sm100.hpp.
__device__ __forceinline__ void tcgen05_ld_32x32b_x64(uint32_t src_addr, uint32_t (&d)[64]) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x64.b32"
               "{%0, %1, %2, %3,"
               "%4, %5, %6, %7,"
               "%8, %9, %10, %11,"
               "%12, %13, %14, %15,"
               "%16, %17, %18, %19,"
               "%20, %21, %22, %23,"
               "%24, %25, %26, %27,"
               "%28, %29, %30, %31,"
               "%32, %33, %34, %35,"
               "%36, %37, %38, %39,"
               "%40, %41, %42, %43,"
               "%44, %45, %46, %47,"
               "%48, %49, %50, %51,"
               "%52, %53, %54, %55,"
               "%56, %57, %58, %59,"
               "%60, %61, %62, %63},"
               "[%64];\n"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]),
                 "=r"(d[7]), "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]),
                 "=r"(d[13]), "=r"(d[14]), "=r"(d[15]), "=r"(d[16]), "=r"(d[17]), "=r"(d[18]),
                 "=r"(d[19]), "=r"(d[20]), "=r"(d[21]), "=r"(d[22]), "=r"(d[23]), "=r"(d[24]),
                 "=r"(d[25]), "=r"(d[26]), "=r"(d[27]), "=r"(d[28]), "=r"(d[29]), "=r"(d[30]),
                 "=r"(d[31]), "=r"(d[32]), "=r"(d[33]), "=r"(d[34]), "=r"(d[35]), "=r"(d[36]),
                 "=r"(d[37]), "=r"(d[38]), "=r"(d[39]), "=r"(d[40]), "=r"(d[41]), "=r"(d[42]),
                 "=r"(d[43]), "=r"(d[44]), "=r"(d[45]), "=r"(d[46]), "=r"(d[47]), "=r"(d[48]),
                 "=r"(d[49]), "=r"(d[50]), "=r"(d[51]), "=r"(d[52]), "=r"(d[53]), "=r"(d[54]),
                 "=r"(d[55]), "=r"(d[56]), "=r"(d[57]), "=r"(d[58]), "=r"(d[59]), "=r"(d[60]),
                 "=r"(d[61]), "=r"(d[62]), "=r"(d[63])
               : "r"(src_addr));
}

// ---- PTX wrappers: GPU-scope acquire, tensor-map prefetch
// ld.global.acquire.gpu: loads a 32-bit value from global memory with acquire semantics at GPU
// scope. It pairs with a release by any other thread on the device (an atomic after
// fence_acq_rel_gpu()): once the load returns the released value, that thread's earlier writes are
// visible here. CUTLASS: ld_acquire in cutlass/barrier.h.
__device__ __forceinline__ int ld_acquire_gpu(const int *ptr) {
  int state = 0;
  asm volatile("ld.global.acquire.gpu.b32 %0, [%1];\n" : "=r"(state) : "l"(ptr) : "memory");
  return state;
}

// prefetch.tensormap: asks for the tensor map at *desc_ptr to be fetched ahead of its first use by
// a TMA instruction. A hint; the kernel issues it once per tensor map at start-up. CUTLASS:
// prefetch_tma_descriptor in cute/arch/copy_sm90_desc.hpp.
__device__ __forceinline__ void prefetch_tensormap(const CUtensorMap *desc_ptr) {
  asm volatile("prefetch.tensormap [%0];" ::"l"(reinterpret_cast<uint64_t>(desc_ptr)) : "memory");
}

// ---- PTX wrappers: item mailbox and claim request
// Each CTA keeps a mailbox of 64-bit words in shared memory; the word of claim k goes to entry k
// modulo kMailboxEntries (protocol: device/tile_scheduler.cuh and the kernels). The claimer of a
// cluster writes every word into the mailbox of its own CTA and into that of its peer; the other
// warps poll the copy in their own CTA. A word holds the claim index and the decoded item
// (pack_item in device/tile_scheduler.cuh). It is written with one volatile 64-bit store and read
// with one volatile 64-bit load, and the protocol depends on a reader never seeing a partly written
// word.
//
// st.volatile of 64 bits to shared address `addr` of this CTA: the claimer's store into its own
// mailbox.
__device__ __forceinline__ void mailbox_store_local(uint32_t addr, uint64_t v) {
  asm volatile("st.volatile.shared.b64 [%0], %1;" ::"r"(addr), "l"(v) : "memory");
}
// The claimer's store into the peer's mailbox: mapa.shared::cluster translates `addr` into the
// address of the same location in the CTA of rank `peer_rank`, and st.volatile.shared::cluster
// writes the 64 bits there. The store is volatile, like the loads of the readers, because nothing
// else orders the claimer and the polling warps of the peer CTA. The peer CTA must still be
// running; the kernel's final cluster barrier guarantees that.
__device__ __forceinline__ void mailbox_store_peer(uint32_t addr, uint32_t peer_rank, uint64_t v) {
  uint32_t ra;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(addr), "r"(peer_rank));
  asm volatile("st.volatile.shared::cluster.b64 [%0], %1;" ::"r"(ra), "l"(v) : "memory");
}
// mbarrier.arrive on a barrier in the shared memory of this CTA: one arrival. The kernel uses it on
// the claim-request barrier (one expected arrival): the producer in the claimer's CTA arrives once
// for every item it wants claimed next, and the claimer waits for that phase with mbarrier_wait,
// suspended instead of polling a shared word.
__device__ __forceinline__ void mbarrier_arrive_local(int mbar_addr) {
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(mbar_addr) : "memory");
}
// ld.volatile of 64 bits from shared address `addr` of this CTA: the reader's side of the mailbox.
__device__ __forceinline__ uint64_t mailbox_load(uint32_t addr) {
  uint64_t v;
  asm volatile("ld.volatile.shared.b64 %0, [%1];" : "=l"(v) : "r"(addr) : "memory");
  return v;
}

// The same three operations with 64-bit atomics: one single-copy-atomic access per word, also for
// the store into the peer CTA's shared memory. The NVFP4 grouped forward kernel publishes its
// claims with these. 64-bit atomic exchange at shared address `addr` of this CTA: the claimer's
// store into its own mailbox.
__device__ __forceinline__ void mailbox_store_local_atomic(uint32_t addr, uint64_t v) {
  uint64_t old; // atomic exchange: one single-copy-atomic 64-bit write; the old value is discarded
  asm volatile("atom.exch.shared::cta.b64 %0, [%1], %2;"
               : "=l"(old)
               : "r"(addr), "l"(v)
               : "memory");
  asm volatile("" ::"l"(old));
}
// The claimer's store into the peer's mailbox: mapa.shared::cluster translates `addr` into the
// address of the same location in the CTA of rank `peer_rank`, and atom.exch.shared::cluster writes
// the 64 bits there. The store is atomic, like the loads of the readers, because nothing else
// orders the claimer and the polling warps of the peer CTA. The peer CTA must still be running; the
// kernel's final cluster barrier guarantees that.
__device__ __forceinline__ void mailbox_store_peer_atomic(uint32_t addr, uint32_t peer_rank,
                                                          uint64_t v) {
  uint32_t ra;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(addr), "r"(peer_rank));
  uint64_t old;
  asm volatile("atom.exch.shared::cluster.b64 %0, [%1], %2;"
               : "=l"(old)
               : "r"(ra), "l"(v)
               : "memory");
  asm volatile("" ::"l"(old));
}
// 64-bit atomic read (atom.or 0) at shared address `addr` of this CTA: the reader's side of the
// mailbox.
__device__ __forceinline__ uint64_t mailbox_load_atomic(uint32_t addr) {
  uint64_t v;
  asm volatile("atom.or.shared::cta.b64 %0, [%1], 0;"
               : "=l"(v)
               : "r"(addr)
               : "memory"); // atomic 64-bit read
  return v;
}

// ---- PTX wrappers: GPU-scope fence
// fence.acq_rel.gpu: memory fence with acquire and release semantics at GPU scope. Followed by an
// atomic or another strong store of this thread it forms a release; preceded by a strong load or an
// atomic that returns a value it forms an acquire (PTX ISA, memory consistency model). CUTLASS:
// red_release in cutlass/barrier.h.
__device__ __forceinline__ void fence_acq_rel_gpu() {
  asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
}

// ---- tcgen05 descriptors
// Encoding of an address or byte offset in a 14-bit field of a shared-memory descriptor: bits 4..17
// of the value (PTX ISA: matrix-descriptor-encode(x) = (x & 0x3FFFF) >> 4). The value must be a
// multiple of 16.
__device__ __host__ inline constexpr uint64_t desc_encode(uint64_t x) {
  return (x & 0x3FFFFULL) >> 4ULL;
}

// Shared-memory descriptor of a K-major operand stored with the 128-byte swizzle: each row belongs
// to one M index and holds the K elements contiguously (64 BF16 = 128 bytes per k-tile). Used for
// the A operand of dgrad. Fields (PTX ISA, tcgen05 shared memory descriptor; UMMA::SmemDescriptor
// in CUTLASS, cute/arch/mma_sm100_desc.hpp):
//   bits [0, 14)    start address `addr`, encoded
//   bits [16, 30)   leading-dimension byte offset: 0, not used for a swizzled K-major operand
//   bits [32, 46)   stride-dimension byte offset, encoded: 1024 bytes, from one group of 8 rows to
//                   the next
//   bits [46, 49)   the fixed value 1
//   bits [49, 52)   base offset: 0, valid because the ring slots start on 1024-byte boundaries
//   bits [61, 64)   swizzle mode 2: 128-byte swizzle, the layout that CU_TENSOR_MAP_SWIZZLE_128B
//                   produces
// The kernel moves from one K16 slice of a k-tile to the next by adding the encoded slice offset to
// the descriptor.
__device__ __host__ inline uint64_t make_desc_k(int addr) {
  const int SBO = 8 * 128;
  return desc_encode(addr) | (desc_encode(SBO) << 32ULL) | (1ULL << 46ULL) | (2ULL << 61ULL);
}

// Shared-memory descriptor of an MN-major operand stored with the 128-byte swizzle: each row
// belongs to one K index and holds 64 elements of M or N contiguously (128 bytes); a ring slot
// holds two such blocks of 64 K rows, one after the other. Used for the B operand of both kinds and
// for the A operand of wgrad. Fields as in make_desc_k, except:
//   bits [16, 30)   leading-dimension byte offset, encoded: 8192 bytes, from one 64-element block
//                   to the next
//   bits [32, 46)   stride-dimension byte offset, encoded: 1024 bytes, from one group of 8 K rows
//                   to the next
// A K16 slice is 16 rows = 2048 bytes, a multiple of the swizzle period, so base offset 0 holds for
// every slice. Mode 2 is the only swizzle available here: the PTX ISA excludes transposed operands
// of kind::f16 from mode 1 (128-byte swizzle with 32-byte atomicity).
__device__ __host__ inline uint64_t make_desc_mn(int addr) {
  const int LBO = 64 * 128; // 8192 bytes, encoded 512
  const int SBO = 8 * 128;  // 1024 bytes, encoded 64
  return desc_encode(addr) | (desc_encode(LBO) << 16ULL) | (desc_encode(SBO) << 32ULL) |
         (1ULL << 46ULL) | (2ULL << 61ULL);
}

// Byte offset, inside a staging buffer, of the 16-byte chunk `chunk16` (0 .. 7) of row `row`. The
// buffer has rows of 128 bytes, is stored with the 128-byte swizzle and starts on a 1024-byte
// boundary: in row r, chunk c lies at chunk position c XOR (r modulo 8). Written this way, a TMA
// store or reduce-add whose tensor map uses CU_TENSOR_MAP_SWIZZLE_128B reads the rows back in
// natural order.
__device__ __host__ inline constexpr int stg_swizzled_offset(int row, int chunk16) {
  return row * 128 + ((chunk16 ^ (row & 7)) << 4);
}

// ---- PTX wrappers: block-scaled MMA (MXFP8 and NVFP4 forward kernels)
// tcgen05.mma.cta_group::2 of a block-scaled kind with the scale factors in TMEM. kCollector: 0 =
// no collector hint, 1 = .collector::a::fill, 2 = .collector::a::lastuse. tsfa / tsfb: TMEM
// addresses of the scale factors (column; bits 31..30 = the byte of the 32-bit cell, which must
// equal the scale id of the instruction descriptor).
enum class BlockScaledKind { kMxf8f6f4, kMxf4nvf4Block16 };
template <BlockScaledKind kKind, int kCollector>
__device__ __forceinline__ void mma_block_scaled(uint32_t d, uint64_t a, uint64_t b, uint32_t id,
                                                 uint32_t sfa, uint32_t sfb, int acc) {
  static_assert(kCollector >= 0 && kCollector <= 2, "collector hint: 0 none, 1 fill, 2 lastuse");
  if constexpr (kKind == BlockScaledKind::kMxf8f6f4) {
    if constexpr (kCollector == 0) {
      asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"
                   "tcgen05.mma.cta_group::2.kind::mxf8f6f4.block_scale [%0], %1, %2, %3, [%5], "
                   "[%6], p;\n\t}" ::"r"(d),
                   "l"(a), "l"(b), "r"(id), "r"(acc), "r"(sfa), "r"(sfb));
    } else if constexpr (kCollector == 1) {
      asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"
                   "tcgen05.mma.cta_group::2.kind::mxf8f6f4.block_scale.collector::a::fill [%0], "
                   "%1, %2, %3, [%5], "
                   "[%6], p;\n\t}" ::"r"(d),
                   "l"(a), "l"(b), "r"(id), "r"(acc), "r"(sfa), "r"(sfb));
    } else {
      asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"
                   "tcgen05.mma.cta_group::2.kind::mxf8f6f4.block_scale.collector::a::lastuse "
                   "[%0], %1, %2, %3, [%5], "
                   "[%6], p;\n\t}" ::"r"(d),
                   "l"(a), "l"(b), "r"(id), "r"(acc), "r"(sfa), "r"(sfb));
    }
  } else {
    if constexpr (kCollector == 0) {
      asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"
                   "tcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.block16 [%0], %1, %2, %3, "
                   "[%5], [%6], p;\n\t}" ::"r"(d),
                   "l"(a), "l"(b), "r"(id), "r"(acc), "r"(sfa), "r"(sfb));
    } else if constexpr (kCollector == 1) {
      asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"
                   "tcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.block16.collector::a::fill "
                   "[%0], %1, %2, %3, "
                   "[%5], [%6], p;\n\t}" ::"r"(d),
                   "l"(a), "l"(b), "r"(id), "r"(acc), "r"(sfa), "r"(sfb));
    } else {
      asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"
                   "tcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.block16.collector::a::"
                   "lastuse [%0], %1, %2, %3, "
                   "[%5], [%6], p;\n\t}" ::"r"(d),
                   "l"(a), "l"(b), "r"(id), "r"(acc), "r"(sfa), "r"(sfb));
    }
  }
}

// cp.async.bulk.prefetch.tensor.2d.L2: brings one box of a tensor into L2 (no shared memory, no
// barrier); a hint.
__device__ __forceinline__ void tma_prefetch_2d(const CUtensorMap *desc_ptr, int32_t crd0,
                                                int32_t crd1, uint64_t cache_hint) {
  asm volatile(
      "cp.async.bulk.prefetch.tensor.2d.L2.global.tile.L2::cache_hint [%0, {%1, %2}], %3;" ::"l"(
          reinterpret_cast<uint64_t>(desc_ptr)),
      "r"(crd0), "r"(crd1), "l"(cache_hint)
      : "memory");
}

// tcgen05.cp.cta_group::2.32x128b.warpx4: copies 32 rows x 16 bytes of shared memory (one swizzled
// scale atom, described by sdesc) into 4 TMEM columns at taddr, the 32 rows replicated into the
// four 32-lane quarters; with .cta_group::2 each CTA of the pair copies from its own shared memory
// into its own TMEM. Issued by the MMA issuer; ordered with its tcgen05.mma in issue order.
// CUTLASS: SM100_UTCCP_4x32dp128bit_2cta.
__device__ __forceinline__ void tcgen05_cp_sf(uint32_t taddr, uint64_t sdesc) {
  asm volatile("tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;" ::"r"(taddr), "l"(sdesc));
}
// Shared-memory descriptor of one scale atom: K-major, no swizzle, core matrices of 8 rows x 16 B;
// the 4 core matrices of the atom's 32 rows are 128 B apart (SBO); one core matrix along the
// 16-byte row (LBO unused).
__device__ __forceinline__ uint64_t make_desc_sf(uint32_t addr) {
  return desc_encode(addr) | (desc_encode(128) << 32) | (1ULL << 46);
}

// tcgen05.ld .32x32b.x32: 32 consecutive 32-bit cells of the thread's TMEM lane (see
// tcgen05_ld_32x32b_x64).
__device__ __forceinline__ void tcgen05_ld_32x32b_x32(uint32_t src_addr, uint32_t (&d)[32]) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x32.b32"
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15,"
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]),
        "=r"(d[7]), "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]),
        "=r"(d[14]), "=r"(d[15]), "=r"(d[16]), "=r"(d[17]), "=r"(d[18]), "=r"(d[19]), "=r"(d[20]),
        "=r"(d[21]), "=r"(d[22]), "=r"(d[23]), "=r"(d[24]), "=r"(d[25]), "=r"(d[26]), "=r"(d[27]),
        "=r"(d[28]), "=r"(d[29]), "=r"(d[30]), "=r"(d[31])
      : "r"(src_addr));
}

// ld.global.acquire.gpu of 64 bits (see ld_acquire_gpu).
__device__ __forceinline__ unsigned long long ld_acquire_gpu_u64(const unsigned long long *p) {
  unsigned long long v;
  asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}

} // namespace minimax::training::ops::gemm::sm100
