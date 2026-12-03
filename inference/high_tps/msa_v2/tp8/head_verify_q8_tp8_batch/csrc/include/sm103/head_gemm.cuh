// NORM and the tensor-core shard GEMM of the request-table head build (tcgen05, BF16 operands, FP32
// accumulation in tensor memory). Layout and split: head_gemm_layout.h. FINISH: head_finish.cuh;
// the private-key format: head::packed_local_top1 (head_ops.cuh).
//
// One call, per rank: NORM writes hidden_norm and the swizzled row image; the GEMM's kGrid
// persistent CTAs each stream their stream-K range of (tile, stage) units: per stage one bulk copy
// (TMA) of the weight block into the A ring and one of the image's first N = 8 B rows into the B
// ring, then 4 K steps of tcgen05.mma M = 128 x N (two N pieces above 256) into the segment's
// accumulator. Per finished tile the epilogue rounds every logit once to BF16, keys it
// (head::packed_local_top1: BF16 value order, then the smaller id) and keeps the CTA's best key per
// row; the CTA publishes one private key per row of the call, the FINISH successor merges the kGrid
// keys of a row and the kWorld ranks.
//
// Warp roles (kGemmThreads = 384): warp 0 lane 0 streams the weight stages (from kernel entry: the
// weights are static), warp 2 lane 0 the image stages (after the programmatic dependency on NORM),
// warp 1 owns the tensor memory (allocation of all 512 columns, release at exit) and its lane 0
// issues the MMAs, warp 3 idles, warps 4..11 run the epilogue: warp w reads lane quarter w % 4 (32
// vocab rows) of the accumulator, every second 16-column chunk from (w - 4) / 4. Barriers: full_a /
// full_b (bulk-copy bytes), done[item] (one tcgen05.commit per stage: its MMAs completed, its A and
// B slots are free), acc_full[acc] (one commit per segment), acc_empty[acc] (the epilogue read the
// accumulator). N <= 256 double-buffers the accumulator (columns 0 / 256), so a segment's epilogue
// overlaps the next segment's MMAs; above 256 one accumulator.
//
// Split tiles: the tail contributor (CTA c + 1, its first segment) writes its FP32 accumulator to
// its partial slot and releases flag c + 1 with the call's epoch; the head contributor (CTA c, its
// last segment) acquires the flag and adds the partial before the rounding. Every logit is thus one
// fixed FP32 accumulation chain, or the fixed sum of the same two chains, whatever the call's row
// count: a row's result never depends on B or on the other rows. The wait goes from a CTA to a
// higher CTA's first segment only, so it completes under any residency.
#pragma once
#include "head_ops.cuh"

#include "head_gemm_layout.h"

namespace m3 {
namespace gemm {

constexpr int kGemmThreads = 384;
constexpr int kWarpA = 0, kWarpMma = 1, kWarpB = 2, kEpiWarp0 = 4;
constexpr int kEpiThreads =
    kGemmThreads - kEpiWarp0 * 32; // 256 = 8 warps, two per tensor-memory lane quarter
static_assert(kEpiThreads == 256, "two epilogue warps per lane quarter");
constexpr unsigned long long kWaitTimeoutNs =
    30ull * 1000 * 1000 * 1000; // a wait this long is a fault: trap

// ---- ring geometry (per call: the B slot grows with N) ------------------------------------------
constexpr uint32_t kRingBytes = 216u * 1024u; // A slots then B slots
constexpr int kMaxA = 12, kMaxB = 12;
constexpr uint32_t kBInFlightBytes =
    96u * 1024u;              // B ring target: about this many image bytes (at least 2 slots)
constexpr int kDoneRing = 16; // done[] barriers, indexed by stage item % kDoneRing
static_assert(kDoneRing > kMaxA && kDoneRing > kMaxB,
              "a done barrier is two phases behind its waiters at most once");
struct Geom {
  int rows;   // the call's rows kQ B
  int n;      // MMA N = the call's rows (a multiple of 8, as M = 128 requires), at most kRowsCap
  int pieces; // N pieces of at most 256 columns
  int nacc;   // accumulators: 2 (N <= 256, columns 0 / 256) or 1
  int da, db; // A / B ring depths
  uint32_t bbytes; // B slot bytes = n x 128
  uint32_t idesc0, idesc1;
};

// ---- shared memory: [ring][barriers][best key per row] from a 1024-byte aligned base ------------
struct alignas(8) GemmBars {
  uint64_t full_a[kMaxA];
  uint64_t full_b[kMaxB];
  uint64_t done[kDoneRing];
  uint64_t acc_full[2];
  uint64_t acc_empty[2];
  uint32_t tmem;  // tensor-memory base address (tcgen05.alloc)
  uint32_t epoch; // this call's epoch (the arena's call count)
};
constexpr uint32_t kBarsOff = kRingBytes;
constexpr uint32_t kBestOff = kBarsOff + (uint32_t(sizeof(GemmBars)) + 127u) / 128u * 128u;
constexpr uint32_t kSmemUsed = kBestOff + uint32_t(kRowsCap) * 4u;
constexpr uint32_t kGemmSmemBytes = kSmemUsed + 1024u; // + the alignment slack of the swizzle atoms
static_assert(kGemmSmemBytes <= 232448u, "dynamic shared memory of one SM103 CTA");

// ---- tcgen05 ------------------------------------------------------------------------------------
namespace tc {
__device__ __forceinline__ void fence_after() {
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}
__device__ __forceinline__ void fence_before() {
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}
// One warp: all 512 columns, address to *dst_s (shared), the allocation permit relinquished (one
// CTA per SM).
constexpr uint32_t kTmemCols = 512;
__device__ __forceinline__ void alloc512(uint32_t dst_s) {
  asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(dst_s),
               "r"(kTmemCols)
               : "memory");
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
}
__device__ __forceinline__ void dealloc512(uint32_t taddr) {
  asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(taddr), "r"(kTmemCols)
               : "memory");
}
// The mbarrier (count 1) completes its phase once every tcgen05 operation this thread issued so far
// completed.
__device__ __forceinline__ void commit(uint32_t bar_s) {
  asm volatile(
      "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(bar_s)
      : "memory");
}
// D (tensor memory) (+)= A (shared) x B (shared)^T, BF16 operands, FP32 accumulation, K = 16.
__device__ __forceinline__ void mma_bf16(uint32_t d_tmem, uint64_t adesc, uint64_t bdesc,
                                         uint32_t idesc, uint32_t acc) {
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"
               "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n\t}" ::"r"(d_tmem),
               "l"(adesc), "l"(bdesc), "r"(idesc), "r"(acc)
               : "memory");
}
// Instruction descriptor, kind::f16: FP32 D (bits 4-5 = 1), BF16 A and B (bits 7-9, 10-12 = 1),
// both K-major (bits 15, 16 clear), N >> 3 at bit 17, M >> 4 at bit 24.
__host__ __device__ constexpr uint32_t idesc_bf16(int n, int m) {
  return (1u << 4) | (1u << 7) | (1u << 10) | (uint32_t(n >> 3) << 17) | (uint32_t(m >> 4) << 24);
}
// Shared-memory descriptor of a K-major operand with the 128-byte swizzle: rows of 128 bytes, SBO =
// 8 rows x 128 B, LBO unused (1), version bit 46, swizzle mode 2 (bits 61-63). The region base is
// 1024-byte aligned; a K step of 16 BF16 (32 bytes) advances the start address inside the swizzle
// atom.
__device__ __forceinline__ uint64_t desc_k128(uint32_t addr) {
  return uint64_t((addr & 0x3FFFFu) >> 4) | (uint64_t(1) << 16) | (uint64_t(1024u >> 4) << 32) |
         (uint64_t(1) << 46) | (uint64_t(2) << 61);
}
// Lane l of the warp: 16 consecutive FP32 columns of tensor-memory lane (taddr lane field + l), the
// load completed (the wait is in the same asm statement, so no use of the registers can be
// scheduled before it).
__device__ __forceinline__ void ld16_wait(uint32_t taddr, float (&r)[16]) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];\n\t"
               "tcgen05.wait::ld.sync.aligned;"
               : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3]), "=f"(r[4]), "=f"(r[5]), "=f"(r[6]),
                 "=f"(r[7]), "=f"(r[8]), "=f"(r[9]), "=f"(r[10]), "=f"(r[11]), "=f"(r[12]),
                 "=f"(r[13]), "=f"(r[14]), "=f"(r[15])
               : "r"(taddr)
               : "memory");
}
} // namespace tc

// ---- waits (a fault traps instead of hanging the device) ----------------------------------------
__device__ __forceinline__ unsigned long long now_ns() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ void bar_wait(uint32_t bar, uint32_t parity) {
  if (mbar_try(bar, parity))
    return;
  const unsigned long long start = now_ns();
  for (;;) {
    uint32_t ok;
    // potentially blocking: the waiting thread is suspended (up to the hint) until the phase
    // completes, so spinning waiters (the epilogue warps during the MMAs) take no issue slots from
    // the MMA and copy threads
    asm volatile("{\n\t.reg .pred P1;\n\tmbarrier.try_wait.parity.shared::cta.b64 P1, [%1], %2, "
                 "%3;\n\tselp.u32 %0, 1, 0, P1;\n\t}"
                 : "=r"(ok)
                 : "r"(bar), "r"(parity), "r"(1000000u)
                 : "memory");
    if (ok)
      return;
    if (now_ns() - start > kWaitTimeoutNs)
      __trap();
  }
}
__device__ __forceinline__ void flag_wait(const uint32_t *flag, uint32_t epoch) {
  if (ld_acquire_gpu(flag) == epoch)
    return;
  const unsigned long long start = now_ns();
  while (ld_acquire_gpu(flag) != epoch) {
    __nanosleep(64);
    if (now_ns() - start > kWaitTimeoutNs)
      __trap();
  }
}
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void epi_sync() {
  asm volatile("bar.sync 1, %0;" ::"n"(kEpiThreads) : "memory");
}
__device__ __forceinline__ void fence_proxy_async_global() {
  asm volatile("fence.proxy.async.global;" ::: "memory");
}

// A ring position advanced item by item: slot and the phase parity of its barrier.
struct SlotIter {
  uint32_t slot, parity, depth;
  __device__ __forceinline__ explicit SlotIter(uint32_t d) : slot(0), parity(0), depth(d) {}
  __device__ __forceinline__ void next() {
    if (++slot == depth) {
      slot = 0;
      parity ^= 1u;
    }
  }
};

__device__ __forceinline__ Geom make_geom(int rows) {
  Geom g;
  g.rows = rows;
  g.n = rows;
  g.pieces = g.n > 256 ? 2 : 1;
  g.nacc = g.n > 256 ? 1 : 2;
  g.bbytes = uint32_t(g.n) * kRowBytes;
  // The B ring holds ~kBInFlightBytes (2..kMaxB slots): the image stage of a slot is reloaded only
  // after the MMAs of the stage db earlier completed, so a deep ring keeps several L2 round trips
  // in flight when the slots are small.
  const int db = int(kBInFlightBytes / g.bbytes);
  g.db = db < 2 ? 2 : (db > kMaxB ? kMaxB : db);
  const int da = int((kRingBytes - uint32_t(g.db) * g.bbytes) / kABytes);
  g.da = da < kMaxA ? da : kMaxA;
  g.idesc0 = tc::idesc_bf16(g.n < 256 ? g.n : 256, kTileM);
  g.idesc1 = tc::idesc_bf16(g.n > 256 ? g.n - 256 : 8, kTileM);
  return g;
}

// ---- segments of a CTA's range: maximal runs of stages of one tile ------------------------------
enum SegKind : int { kSegWhole = 0, kSegTail = 1, kSegHead = 2 };
struct Seg {
  int tile, s0, s1; // stages [s0, s1) of the tile
  __device__ __forceinline__ int kind() const {
    return s0 > 0 ? kSegTail : (s1 < kStages ? kSegHead : kSegWhole);
  }
};
__device__ __forceinline__ Seg next_seg(int &u, int u1) {
  Seg s;
  s.tile = u / kStages;
  s.s0 = u - s.tile * kStages;
  const int left = u1 - u;
  s.s1 = s.s0 + left < kStages ? s.s0 + left : kStages;
  u += s.s1 - s.s0;
  return s;
}

// ---- NORM: CTA t normalizes row t of the call, writing hidden_norm and the image -------------
// z = RN(FP32(x) + FP32(residual)); the sum of the RN squares runs as four FP32 chains per thread,
// a warp butterfly and the tree over the four warp partials of torch_tree_mean, mean = RN(sum
// RN(1 / kH)); rs = head_rs(mean); n = B(RN(RN(z rs) RN(1 + g))).
__device__ __forceinline__ void norm_row(const HeadArgs &a, uint8_t *arena, int t, float *red,
                                         int tid, int lane, int warp) {
  const __nv_bfloat16 *xr = a.x + size_t(t) * kH;
  const __nv_bfloat16 *rr = a.residual + size_t(t) * kH;
  constexpr int kNormThreads = 128;
  constexpr int kVectors = kH / (8 * kNormThreads);
  float z[8 * kVectors];
  uint4 gamma[kVectors];
  float sums[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int i = 0; i < kVectors; ++i) {
    const int vec = tid + i * kNormThreads;
    const uint4 x = reinterpret_cast<const uint4 *>(xr)[vec];
    const uint4 r = reinterpret_cast<const uint4 *>(rr)[vec];
    gamma[i] = reinterpret_cast<const uint4 *>(a.gamma)[vec];
    const uint32_t xw[4] = {x.x, x.y, x.z, x.w};
    const uint32_t rw[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      z[8 * i + 2 * j] = __fadd_rn(bf16_lo(xw[j]), bf16_lo(rw[j]));
      z[8 * i + 2 * j + 1] = __fadd_rn(bf16_hi(xw[j]), bf16_hi(rw[j]));
      const float z0 = z[8 * i + 2 * j], z1 = z[8 * i + 2 * j + 1];
      sums[j] = __fadd_rn(sums[j], __fmul_rn(z0, z0));
      sums[j] = __fadd_rn(sums[j], __fmul_rn(z1, z1));
    }
  }
  const float sum = warp_sum(__fadd_rn(__fadd_rn(sums[0], sums[1]), __fadd_rn(sums[2], sums[3])));
  if (lane == 0)
    red[warp] = sum;
  asm volatile("bar.sync 1, 128;" ::: "memory");
  const float partial = lane < kNormThreads / 32 ? red[lane] : 0.f;
  const float mean = torch_tree_mean<kH>(partial);
  const float rs = head::head_rs(mean);
  uint8_t *img = arena + arena::kBImg;
#pragma unroll
  for (int i = 0; i < kVectors; ++i) {
    const int vec = tid + i * kNormThreads;
    const uint4 gg = gamma[i];
    const uint32_t gw[4] = {gg.x, gg.y, gg.z, gg.w};
    uint32_t nw[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float n0 = __fmul_rn(__fmul_rn(z[8 * i + 2 * j], rs), __fadd_rn(1.f, bf16_lo(gw[j])));
      const float n1 =
          __fmul_rn(__fmul_rn(z[8 * i + 2 * j + 1], rs), __fadd_rn(1.f, bf16_hi(gw[j])));
      nw[j] = pack_bf16x2(n0, n1);
    }
    const uint4 out = make_uint4(nw[0], nw[1], nw[2], nw[3]);
    reinterpret_cast<uint4 *>(a.hidden_norm + size_t(t) * kH)[vec] = out;
    *reinterpret_cast<uint4 *>(img + img_vec_off(t, vec)) = out;
  }
  // The NORM grid's completion publishes every row; the GEMM's image copies follow its programmatic
  // wait.
}

// ---- GEMM roles ---------------------------------------------------------------------------------
// Weight stream: the A block of every stage of the range, in order, as its slot frees up (done of
// the item da before).
__device__ __forceinline__ void produce_a(const HeadArgs &a, const Geom &g, int u0, int u1,
                                          uint32_t ring_a, GemmBars *bars) {
  const uint64_t policy = l2_evict_first(); // streamed once per call
  SlotIter sa{uint32_t(g.da)}, sd{uint32_t(kDoneRing)};
  int tile = u0 / kStages, stage = u0 - tile * kStages;
  for (int u = u0, i = 0; u < u1; ++u, ++i) {
    if (i >= g.da) { // item i - da retired its MMAs: its slot is free
      bar_wait(smem_u32(&bars->done[sd.slot]), sd.parity);
      sd.next();
    }
    const uint32_t bytes = a_block_bytes(tile), full = smem_u32(&bars->full_a[sa.slot]);
    mbar_arrive_expect_tx(full, bytes);
    bulk_g2s_hint(ring_a + sa.slot * kABytes, a.pages + a_block_off(tile, stage), bytes, full,
                  policy);
    sa.next();
    if (++stage == kStages) {
      stage = 0;
      ++tile;
    }
  }
}

// Image stream: the first N image rows of every stage of the range (after NORM completed), as its
// slot frees up.
__device__ __forceinline__ void produce_b(const HeadArgs &a, const Geom &g, int u0, int u1,
                                          uint32_t ring_b, GemmBars *bars) {
  pdl_wait();                 // NORM's hidden rows and image are complete and visible
  fence_proxy_async_global(); // its generic-proxy stores, then the bulk copies' async-proxy reads
  const uint8_t *img = a.peers[a.rank] + arena::kBImg;
  SlotIter sb{uint32_t(g.db)}, sd{uint32_t(kDoneRing)};
  int stage = u0 % kStages;
  for (int u = u0, i = 0; u < u1; ++u, ++i) {
    if (i >= g.db) {
      bar_wait(smem_u32(&bars->done[sd.slot]), sd.parity);
      sd.next();
    }
    const uint32_t full = smem_u32(&bars->full_b[sb.slot]);
    mbar_arrive_expect_tx(full, g.bbytes);
    bulk_g2s(ring_b + sb.slot * g.bbytes, img + size_t(stage) * kImgStageBytes, g.bbytes, full);
    sb.next();
    if (++stage == kStages)
      stage = 0;
  }
}

// MMA issue (one thread): per segment its accumulator (after the epilogue freed it), per stage 4 K
// steps x pieces.
__device__ __forceinline__ void issue_mma(const Geom &g, int u0, int u1, uint32_t ring_a,
                                          uint32_t ring_b, uint32_t tmem, GemmBars *bars) {
  SlotIter sa{uint32_t(g.da)}, sb{uint32_t(g.db)}, sd{uint32_t(kDoneRing)};
  uint32_t seg_no = 0;
  for (int u = u0; u < u1;) {
    const Seg s = next_seg(u, u1);
    const uint32_t acc = g.nacc == 2 ? (seg_no & 1u) : 0u, use = g.nacc == 2 ? seg_no >> 1 : seg_no;
    if (use > 0)
      bar_wait(smem_u32(&bars->acc_empty[acc]), (use - 1u) & 1u);
    tc::fence_after();
    const uint32_t d = tmem + acc * 256u;
    for (int st = s.s0; st < s.s1; ++st) {
      bar_wait(smem_u32(&bars->full_a[sa.slot]), sa.parity);
      bar_wait(smem_u32(&bars->full_b[sb.slot]), sb.parity);
      tc::fence_after();
      const uint32_t a_s = ring_a + sa.slot * kABytes, b_s = ring_b + sb.slot * g.bbytes;
#pragma unroll
      for (int k = 0; k < kStageK / 16; ++k) {
        const uint64_t adesc = tc::desc_k128(a_s + uint32_t(32 * k));
        const uint32_t accumulate = (st > s.s0 || k > 0) ? 1u : 0u;
        tc::mma_bf16(d, adesc, tc::desc_k128(b_s + uint32_t(32 * k)), g.idesc0, accumulate);
        if (g.pieces == 2)
          tc::mma_bf16(d + 256u, adesc, tc::desc_k128(b_s + 256u * kRowBytes + uint32_t(32 * k)),
                       g.idesc1, accumulate);
      }
      tc::commit(smem_u32(
          &bars->done[sd.slot])); // frees the stage's A and B slots once its MMAs completed
      sa.next();
      sb.next();
      sd.next();
    }
    tc::commit(smem_u32(&bars->acc_full[acc])); // the segment's accumulator is complete
    ++seg_no;
  }
  // The last stage's done arrival has landed before the CTA can leave (its acc_full arrival is
  // waited by the epilogue).
  if (u1 > u0) {
    const uint32_t last = uint32_t(u1 - u0 - 1);
    bar_wait(smem_u32(&bars->done[last % kDoneRing]), (last / kDoneRing) & 1u);
  }
}

// Epilogue (warps 4..11): per segment wait for its accumulator; a tail segment publishes its FP32
// partial, a whole or head segment (the latter plus the partial of CTA c + 1) keys every logit and
// merges the column maxima into best[row].
__device__ __forceinline__ void epilogue(const HeadArgs &a, const Geom &g, int cta, int u0, int u1,
                                         uint32_t tmem, GemmBars *bars, uint32_t *best, int tid,
                                         int lane, int warp) {
  const int etid = tid - kEpiWarp0 * 32;
  const int quarter = warp & 3, half = (warp - kEpiWarp0) >> 2;
  const int row = 32 * quarter + lane; // the tile row (vocab) of this thread
  const uint32_t lane_base = tmem + (uint32_t(32 * quarter) << 16);
  uint8_t *arena = a.peers[a.rank];
  uint32_t *flags = reinterpret_cast<uint32_t *>(arena + kFlagsOff);
  if (etid == 0) {
    pdl_wait(); // NORM's call count is visible
    bars->epoch = *reinterpret_cast<volatile const uint32_t *>(arena + kEpochWordOff);
  }
  __syncwarp();
  epi_sync();
  const uint32_t epoch = bars->epoch;
  const int chunks =
      (g.n + 15) / 16; // the last chunk of an odd B reads 8 columns past N: never merged
  uint32_t seg_no = 0;
  for (int u = u0; u < u1;) {
    const Seg s = next_seg(u, u1);
    const int kind = s.kind();
    const uint32_t acc = g.nacc == 2 ? (seg_no & 1u) : 0u, use = g.nacc == 2 ? seg_no >> 1 : seg_no;
    bar_wait(smem_u32(&bars->acc_full[acc]), use & 1u);
    tc::fence_after();
    const uint32_t tbase = lane_base + acc * 256u;
    const float4 *part_in = nullptr;
    if (kind == kSegHead) { // the tail stages of this tile: CTA c + 1's partial of this call
      if (etid == 0)
        flag_wait(flags + cta + 1, epoch);
      __syncwarp();
      epi_sync();
      __threadfence();
      part_in = a.carry + size_t(cta + 1) * kPartialQuads + row;
    }
    float4 *part_out = a.carry + size_t(cta) * kPartialQuads + row;
    const int local = s.tile * kTileM + row;
    const bool valid = local < kV16; // rows past the shard never win
    const uint32_t gid = uint32_t(a.rank) * uint32_t(kV16) + uint32_t(local);
    for (int j = half; j < chunks; j += 2) {
      float v[16];
      tc::ld16_wait(tbase + uint32_t(16 * j), v);
      if (kind == kSegTail) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
          part_out[size_t(4 * j + i) * kTileM] =
              make_float4(v[4 * i], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]);
        continue;
      }
      if (kind == kSegHead) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float4 p = __ldcg(part_in + size_t(4 * j + i) * kTileM);
          v[4 * i] = __fadd_rn(v[4 * i], p.x);
          v[4 * i + 1] = __fadd_rn(v[4 * i + 1], p.y);
          v[4 * i + 2] = __fadd_rn(v[4 * i + 2], p.z);
          v[4 * i + 3] = __fadd_rn(v[4 * i + 3], p.w);
        }
      }
      uint32_t mine = 0u;
#pragma unroll
      for (int c = 0; c < 16; ++c) {
        // exactly one BF16 rounding before the comparison; the key orders by (value, smaller id)
        const uint32_t key = valid ? head::packed_local_top1(round_bf16(v[c]), gid, a.rank) : 0u;
        const uint32_t m = __reduce_max_sync(0xffffffffu, key);
        mine = lane == c ? m : mine;
      }
      const int col = 16 * j + lane;
      if (lane < 16 && col < g.rows)
        atomicMax(best + col, mine);
    }
    if (kind ==
        kSegTail) { // publish the partial: every thread's stores, then the release of the flag
      __threadfence();
      epi_sync();
      if (etid == 0)
        st_release_gpu(flags + cta, epoch);
      __syncwarp();
    }
    tc::fence_before();
    epi_sync();
    if (etid == 0)
      mbar_arrive(smem_u32(&bars->acc_empty[acc]));
    __syncwarp();
    ++seg_no;
  }
  epi_sync();
  // One private key per row of the call: head_finish_pdl acquires the completed grid before reading
  // them.
  for (int r = etid; r < g.rows; r += kEpiThreads)
    *reinterpret_cast<uint32_t *>(arena + arena::local_cta_off(r, cta)) = best[r];
}

__device__ __forceinline__ void gemm_cta(const HeadArgs &a, uint8_t *dyn) {
  const int cta = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const uint32_t base = (smem_u32(dyn) + 1023u) & ~1023u;
  uint8_t *smem = dyn + (base - smem_u32(dyn));
  GemmBars *bars = reinterpret_cast<GemmBars *>(smem + kBarsOff);
  uint32_t *best = reinterpret_cast<uint32_t *>(smem + kBestOff);
  const int requests = call_requests(a); // a public input: read before the wait
  if (requests > kBatchCap)
    __trap(); // outside the declared domain [1, kBatchCap]: fault, never overrun
  if (requests <= 0)
    return; // no rows (FINISH serves no request either); nothing is published
  const Geom g = make_geom(requests * kQ);
  const int u0 = cta_unit_begin(cta), u1 = cta_unit_begin(cta + 1);
  if (tid == 0) {
    for (int i = 0; i < kMaxA; ++i)
      mbar_init(smem_u32(&bars->full_a[i]), 1);
    for (int i = 0; i < kMaxB; ++i)
      mbar_init(smem_u32(&bars->full_b[i]), 1);
    for (int i = 0; i < kDoneRing; ++i)
      mbar_init(smem_u32(&bars->done[i]), 1);
    for (int i = 0; i < 2; ++i) {
      mbar_init(smem_u32(&bars->acc_full[i]), 1);
      mbar_init(smem_u32(&bars->acc_empty[i]), 1);
    }
    mbar_fence_init();
  }
  __syncwarp();
  if (warp == kWarpMma)
    tc::alloc512(smem_u32(&bars->tmem));
  if (warp >= kEpiWarp0)
    for (int r = tid - kEpiWarp0 * 32; r < kRowsCap; r += kEpiThreads)
      best[r] = 0u;
  tc::fence_before();
  __syncthreads();
  tc::fence_after();
  if (tid == 0)
    cudaTriggerProgrammaticLaunchCompletion(); // FINISH may be scheduled; its wait needs the
                                               // complete grid
  const uint32_t tmem = bars->tmem;
  const uint32_t ring_a = base, ring_b = base + uint32_t(g.da) * kABytes;
  if (warp == kWarpA) {
    if (lane == 0)
      produce_a(a, g, u0, u1, ring_a, bars);
    __syncwarp();
  } else if (warp == kWarpB) {
    if (lane == 0)
      produce_b(a, g, u0, u1, ring_b, bars);
    __syncwarp();
  } else if (warp == kWarpMma) {
    if (lane == 0)
      issue_mma(g, u0, u1, ring_a, ring_b, tmem, bars);
    __syncwarp();
  } else if (warp >= kEpiWarp0) {
    epilogue(a, g, cta, u0, u1, tmem, bars, best, tid, lane, warp);
  }
  tc::fence_before();
  __syncthreads();
  if (warp == kWarpMma) {
    tc::fence_after();
    tc::dealloc512(tmem);
  }
}

} // namespace gemm
} // namespace m3
