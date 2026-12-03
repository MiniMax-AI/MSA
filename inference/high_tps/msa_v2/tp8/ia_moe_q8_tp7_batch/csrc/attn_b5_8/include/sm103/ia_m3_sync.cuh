#pragma once
// PTX wrappers of the attention kernel: ordered global loads, stores and reductions, the 16-B
// records, named barriers, the counter lines, mbarriers, bulk and cp.async copies, shared memory
// accesses and warp reductions.
#include "ia_m3_abi.h"

namespace m3ia {

// The shared::cta address of p. The kernel is never launched as a cluster (the launch block of the
// shared ABI sets no cluster dimension: every CTA is rank 0 of its own one-CTA cluster), so the
// conversion's cluster-window bits (24 and up, SR_CgaCtaId << 24) are zero and the address is its
// low 24 bits (the dynamic shared memory ends below 2^18). The mask lets ptxas fold the conversion
// of a shared symbol (S2UR SR_CgaCtaId, shift, or) into a constant instead of re-materializing it
// in every loop iteration that forms a barrier or buffer address; the value is the same. Generic
// pointers into the dynamic shared memory are made from these addresses as well (smem_generic
// below: ia_tp7m_body.cuh Ctx::smem, the item's Smem view), so the compiler's own shared accesses
// through them use the folded base.
__device__ __forceinline__ uint32_t smem_u32(const void *p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p)) & 0x00ffffffu;
}
// The generic pointer of shared::cta address a (the inverse of smem_u32).
__device__ __forceinline__ uint8_t *smem_generic(uint32_t a) {
  return static_cast<uint8_t *>(__cvta_shared_to_generic(a));
}

__device__ __forceinline__ uint32_t ld_relaxed_gpu(const uint32_t *a) {
  uint32_t v;
  asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(a) : "memory");
  return v;
}
__device__ __forceinline__ void st_relaxed_gpu(uint32_t *a, uint32_t v) {
  asm volatile("st.relaxed.gpu.global.b32 [%0], %1;" ::"l"(a), "r"(v) : "memory");
}
__device__ __forceinline__ void red_release_gpu_add(uint32_t *a, uint32_t v) {
  asm volatile("red.release.gpu.global.add.u32 [%0], %1;" ::"l"(a), "r"(v) : "memory");
}
// The asynchronous release reduction (PTX ISA 8.7, sm_90+: red.async.release.gpu.global): "a strong
// memory operation with .release semantics at the scope specified by .scope", i.e. the same release
// as red.release.gpu (prior writes of the thread and, through a preceding barrier, of its CTA
// ordered before it), but the issuing thread does not block on the release: SASS MEMBAR.ALL.CTA +
// UREDGR.E.ADD.STRONG.GPU instead of MEMBAR.ALL.GPU + REDG (nvcc 13.2, sm_103a). Used for the PROJ
// unit arrivals and the O-image arrival; the X-ready arrivals use the fence + relaxed form
// (rep_arrive).
__device__ __forceinline__ void red_async_release_gpu_add(uint32_t *a, uint32_t v) {
  asm volatile("red.async.release.gpu.global.add.u32 [%0], %1;" ::"l"(a), "r"(v) : "memory");
}
__device__ __forceinline__ void red_relaxed_gpu_add(uint32_t *a, uint32_t v) {
  asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" ::"l"(a), "r"(v) : "memory");
}
__device__ __forceinline__ void fence_acquire_gpu() {
  asm volatile("fence.acquire.gpu;" ::: "memory");
}

__device__ __forceinline__ void fence_acq_rel_gpu() {
  asm volatile("fence.acq_rel.gpu;" ::: "memory");
}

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

__device__ __forceinline__ void st_rec_gpu(void *a, uint32_t w0, uint32_t w1, uint32_t w2,
                                           uint32_t w3) {
  const uint64_t lo = uint64_t(w0) | (uint64_t(w1) << 32), hi = uint64_t(w2) | (uint64_t(w3) << 32);
  asm volatile(
      "{\n\t.reg .b128 r;\n\tmov.b128 r, {%1, %2};\n\tst.relaxed.gpu.global.b128 [%0], r;\n\t}" ::
          "l"(a),
      "l"(lo), "l"(hi)
      : "memory");
}
__device__ __forceinline__ void ld_rec_gpu(const void *a, uint64_t &lo, uint64_t &hi) {
  asm volatile(
      "{\n\t.reg .b128 r;\n\tld.relaxed.gpu.global.b128 r, [%2];\n\tmov.b128 {%0, %1}, r;\n\t}"
      : "=l"(lo), "=l"(hi)
      : "l"(a)
      : "memory");
}

// ---- the tag of this copy's self-validating records in slot bytes that other formats share ----
// The OPROJ pair records (the slot's panel region MegaArgs::panel_partial, bytes [0, 56 x 64 KiB):
// ia_tp7m_oproj.cuh) and the segment records (value records in the slot's kPvIn slots 0 .. 3, lse
// records in slots 4 .. 5, G = 2: ia_tp7m_item.cuh) carry the call's full slot epoch e in one word
// (word 2; word 1 of an lse record) and rec_tag(e) = 0xFFA00000 | (e & 0x1FFFFF) in word 3; a
// reader uses a record only when both words are the call's. rec_tag(e) has the sign bit set, the
// exponent field all ones, bit 22 clear and bit 21 set: a negative signaling NaN as an FP32 word,
// and its upper half (0xFFA0 .. 0xFFBF) a bf16 signaling NaN. The other formats that write those
// bytes write only:
//   - FP32 values: attn/, attn_b2_4 and attn_b17_32's [token][kH] partials in the panel region,
//     attn_b9_16's FP32 slices there, and the FP32 lse and zero words of attn/ and attn_b2_4 in
//     kPvIn: finite, +-inf or the canonical NaN, never a signaling NaN (no FP32 operation produces
//     one). Their BF16 O pairs also cannot have a signaling NaN in the upper half;
//   - attn_b9_16's tag nonfinite_tag (a quiet NaN, bit 22 set) and its positive magics: the flag
//     magic 0x7FA5C3E1 in its panel flags at (56 + tile) x 64 KiB, past this copy's pair records,
//     and the check words 0x7FA5D200 .. 0x7FA5D3FF of its G = 2 kPvIn records in slots 0 .. 3 (with
//     packed BF16 values, the FP32 lse and the check word in words 0..2); at G = 1 it writes no
//     kPvIn word;
//   - attn_b17_32's tag rec_tag_nan (a quiet NaN, bits 31 .. 22 set) and its finite magics, in its
//     records of the panel's token row 511, past this copy's pair records;
//   - the lse -inf at + 384 of kPvIn slot 0 for an item without a tile (attn_b17_32 and
//     attn_b33_64, G = 1 at every N of either).
// So no word another format writes equals rec_tag(e) for any e, and a record of this copy from an
// earlier call carries another epoch in its epoch word (the slot's epoch, one per call, wraps only
// after 2^32 calls).
__host__ __device__ constexpr uint32_t rec_tag(uint32_t e) {
  return 0xFFA00000u | (e & 0x001FFFFFu);
}
static_assert(rec_tag(0u) == 0xFFA00000u && rec_tag(0xFFFFFFFFu) == 0xFFBFFFFFu &&
                  (rec_tag(0x00ABCDEFu) & 0xFFE00000u) == 0xFFA00000u,
              "rec_tag: sign set, exponent all ones, bit 22 clear, bit 21 set, for every epoch");

__device__ __forceinline__ void consumer_sync() {
  asm volatile("bar.sync 1, %0;" ::"n"(kConsumerThreads) : "memory");
}
__device__ __forceinline__ void producer_sync() {
  asm volatile("bar.sync 2, %0;" ::"n"(kProducerThreads) : "memory");
}
__device__ __forceinline__ void named_sync(int id, int threads) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(threads) : "memory");
}

// Counter line id of the arena's counter set of request count b (arena::counter_set_off): every
// call uses the set of its own B (the request table's).
struct Counter {
  uint32_t *word;
  __device__ __forceinline__ static Counter at(uint8_t *arena, int b, int id) {
    return Counter{reinterpret_cast<uint32_t *>(arena + arena::counter_set_off(b) +
                                                size_t(id) * arena::kCounterLine)};
  }

  __device__ __forceinline__ void arrive(int tid, bool presynced) const {
    if (!presynced)
      consumer_sync();
    if (tid == 0)
      red_release_gpu_add(word, 1u);
  }
  __device__ __forceinline__ bool reached(uint32_t target) const {
    return static_cast<int32_t>(ld_relaxed_gpu(word) - target) >= 0;
  }

  __device__ __forceinline__ void spin(uint32_t target) const {
    while (!reached(target)) {
    }
    fence_acquire_gpu();
  }

  __device__ __forceinline__ void wait(int tid, uint32_t target) const {
    if (tid == 0)
      spin(target);
    consumer_sync();
  }
};

// X-ready (kCntXqAttnReady and its kCntReps - 1 replica lines, x_ready_line): one release arrival
// of `add` on every replica line of the counter set of request count b; a reader polls the replica
// sel & (kCntReps - 1) (rep_counter), so the pollers spread over the four lines.
static_assert(x_ready_line(kCntReps - 1) < kCntPvIn,
              "the X-ready replicas precede the split-merge lines");
__device__ __forceinline__ void rep_arrive(uint8_t *arena, int b, int tid, uint32_t add = 1u) {
  if (tid == 0) {
    fence_acq_rel_gpu();
#pragma unroll
    for (int r = 0; r < kCntReps; ++r)
      red_relaxed_gpu_add(Counter::at(arena, b, x_ready_line(r)).word, add);
  }
}
__device__ __forceinline__ Counter rep_counter(uint8_t *arena, int b, int sel) {
  return Counter::at(arena, b, x_ready_line(sel & (kCntReps - 1)));
}

__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_fence_init() {
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n\t.reg .pred P1;\n\tWAIT_%=:\n\tmbarrier.try_wait.parity.shared::cta.b64 P1, "
               "[%0], %1;\n\t"
               "@P1 bra DONE_%=;\n\tbra WAIT_%=;\n\tDONE_%=:\n\t}" ::"r"(bar),
               "r"(parity)
               : "memory");
}
__device__ __forceinline__ void mbar_inval(uint32_t bar) {
  asm volatile("mbarrier.inval.shared::cta.b64 [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ bool mbar_try(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n\t.reg .pred P1;\n\tmbarrier.try_wait.parity.shared::cta.b64 P1, [%1], "
               "%2;\n\tselp.u32 %0, 1, 0, P1;\n\t}"
               : "=r"(ok)
               : "r"(bar), "r"(parity)
               : "memory");
  return ok != 0;
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_arrive_count(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes)
               : "memory");
}
__device__ __forceinline__ uint64_t l2_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst_smem, const void *src, uint32_t bytes,
                                         uint32_t bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::
          "r"(dst_smem),
      "l"(src), "r"(bytes), "r"(bar)
      : "memory");
}
__device__ __forceinline__ void bulk_g2s_hint(uint32_t dst_smem, const void *src, uint32_t bytes,
                                              uint32_t bar, uint64_t policy) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
               "[%0], [%1], %2, [%3], %4;" ::"r"(dst_smem),
               "l"(src), "r"(bytes), "r"(bar), "l"(policy)
               : "memory");
}
__device__ __forceinline__ void prefetch_l2_bulk(const void *src, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src), "r"(bytes) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ uint32_t lds_u32(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a));
  return v;
}
__device__ __forceinline__ float lds_f32(uint32_t a) {
  float v;
  asm volatile("ld.shared.f32 %0, [%1];" : "=f"(v) : "r"(a));
  return v;
}
__device__ __forceinline__ uint4 lds_128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "r"(a));
  return v;
}

__device__ __forceinline__ uint2 lds_64(uint32_t a) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a));
  return v;
}
__device__ __forceinline__ void sts_128(uint32_t a, uint4 v) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(a), "r"(v.x), "r"(v.y), "r"(v.z),
               "r"(v.w)
               : "memory");
}
__device__ __forceinline__ void sts_64(uint32_t a, uint2 v) {
  asm volatile("st.shared.v2.u32 [%0], {%1,%2};" ::"r"(a), "r"(v.x), "r"(v.y) : "memory");
}

__device__ __forceinline__ float warp_max(float v) {
  float r;
  asm volatile("redux.sync.max.f32 %0, %1, 0xffffffff;" : "=f"(r) : "f"(v));
  return r;
}

} // namespace m3ia
