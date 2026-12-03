#pragma once
#include "include/sm100/collective/op_input_pack.cuh"
#include "include/sm100/collective/op_router.cuh"
#include "include/sm100/common/tc.cuh"
#include "include/sm100/common/tma.cuh"

namespace mega_moe_b3_4::kernels {
// Dynamic stage-2 schedule. The call's work units are numbered by tickets:
// tickets [0, 6G) are FC1 units (group-major, 6 tiles per group), tickets
// [6G, 14G) FC2 units (group-major, 8 units per group), larger tickets end a
// CTA's stage 2. A CTA's producer thread claims tickets from one per-call
// counter, one unit ahead of the unit it streams, and publishes them in
// order through the unit queue. Every FC1 ticket is claimed before any FC2
// ticket, so a CTA's units are its FC1 units, then its FC2 units, and a CTA
// that waits on FC1 publications (staging an FC2 B operand) has drained all
// of its own FC1 units first.
struct Unit {
  int ticket, groups;
  __device__ bool valid() const { return ticket < groups * (kFc1Units + kFc2Units); }
  __device__ bool fc1() const { return ticket < groups * kFc1Units; }
  __device__ int group() const {
    return fc1() ? ticket / kFc1Units : (ticket - groups * kFc1Units) / kFc2Units;
  }
  __device__ int tile() const {
    return fc1() ? ticket % kFc1Units : (ticket - groups * kFc1Units) % kFc2Units;
  }
  __device__ int pages() const { return fc1() ? kFc1UnitPages : kFc2UnitPages; }
};
__device__ __forceinline__ uint32_t *work_counter(Args const &a, uint32_t parity) {
  return reinterpret_cast<uint32_t *>(arena(a) + kWorkCounter + 16 * parity);
}
// Queue entry i, read by every lane of a reader warp (or by the MMA issuer
// thread alone, single = true); lane 0 releases the entry.
__device__ __forceinline__ Unit queue_read(int i, bool single = false) {
  int const slot = i % kQueueDepth;
  wait_bar(bar(kBarUnitFull + slot * 8), (i / kQueueDepth) & 1);
  int const ticket = *reinterpret_cast<int volatile *>(smem_at<int>(kUnitQueue) + slot);
  if (!single)
    __syncwarp();
  if (single || (threadIdx.x & 31) == 0)
    arrive_bar(bar(kBarUnitEmpty + slot * 8));
  return {ticket, group_total()};
}
__device__ __forceinline__ void queue_push(int i, int ticket) {
  int const slot = i % kQueueDepth;
  if (i >= kQueueDepth)
    wait_bar(bar(kBarUnitEmpty + slot * 8), ((i / kQueueDepth) - 1) & 1);
  *reinterpret_cast<int volatile *>(smem_at<int>(kUnitQueue) + slot) = ticket;
  arrive_bar(bar(kBarUnitFull + slot * 8));
}

// FC2 output record of route r, FC2 unit u, accumulator lane j.
__device__ __forceinline__ uint8_t *routed_record(Args const &a, int r, int u, int j) {
  return arena(a) + kRoutedOut + size_t(r) * kRoutedOutRouteBytes + (size_t(u) * 128 + j) * 16;
}
__device__ __forceinline__ uint8_t *ring_page(int slot) {
  return dynamic_smem() + kRing + slot * kPageBytes;
}

// Request page p of FC1 unit (expert, tile) into ring slot `slot`.
__device__ __forceinline__ void request_fc1_page(KernelArgs const &k, int expert, int tile, int p,
                                                 int slot) {
  uint8_t *const dst = ring_page(slot);
  uint32_t const raw = bar(kBarRaw + slot * 8), loaded = bar(kBarLoaded + slot * 8);
  // 64 gate + 64 up rows of the unit's tile over one K768 page.
  expect_bytes(raw, kPageScales);
  expect_bytes(loaded, kPageValues);
  tensor_load3(dst + kPageValues, &k.maps.map[RoutedFc1Scale], p * 48, tile * 64, 2 * expert, raw,
               true);
  tensor_load5(dst, &k.maps.map[RoutedFc1Value], 0, 0, p * 3, tile * 8, 2 * expert, loaded);
}
// The first kEarlyPages pages of the CTA's first unit (ticket `role`, an FC1
// unit of an own-first group), requested before the groups are complete.
__device__ inline void request_early_pages(KernelArgs const &k, int role) {
  int const expert = group_expert(role / kFc1Units), tile = role % kFc1Units;
  for (int p = 0; p < kEarlyPages; ++p)
    request_fc1_page(k, expert, tile, p, p);
}

// The combine inputs of this CTA's segments role, role + R, ... (at most
// three), prefetched into L2 once the CTA's stage 2 is ending (the producer
// has claimed past the last unit): the shared partial rows its pushers read
// and the residual rows its receives read (this group's tokens only), both
// last touched long before (or never) in this call, so the final pushes and
// receives do not wait on HBM.
__device__ inline void prefetch_combine_inputs(Args const &a, int role, int routed) {
  int const own = own_group(a);
  for (int segment = role; segment < kFc2Units * a.tokens; segment += routed) {
    int const t = segment / kFc2Units, u = segment % kFc2Units;
    asm volatile("cp.async.bulk.prefetch.L2.global [%0],%1;" ::"l"(
                     arena(a) + kSharedPartials + (size_t(t) * H + size_t(u) * kFc2Rows) * 2),
                 "r"(kFc2Rows * 2)
                 : "memory");
    if (token_group(a, t) == own)
      asm volatile(
          "cp.async.bulk.prefetch.L2.global [%0],%1;" ::"l"(
              a.attention_residual + size_t(t - group_begin(a, own)) * H + size_t(u) * kFc2Rows),
          "r"(kFc2Rows * 2)
          : "memory");
  }
}

// ---- TMA producer: one thread claims the units and streams every page ----
// The first ticket of routed CTA `role` is `role` itself (no claim on the
// critical path); later tickets come from the counter, offset by the number
// of routed CTAs.
__device__ inline void routed_produce(KernelArgs const &k, int role, int routed, bool router_job,
                                      uint32_t generation) {
  uint32_t *const counter = work_counter(k.a, generation & 1u);
  int const groups = group_total();
  if (router_job)
    wait_bar(bar(kBarRouterRetired), 0);
  Unit u{role, groups};
  queue_push(0, u.ticket);
  // The first pages of an own-first first unit were requested early.
  int const early = role < kFc1Units * own_groups() ? kEarlyPages : 0;
  int page = 0;
  for (int i = 0; u.valid(); ++i) {
    // The next unit is claimed and published with this unit's last page
    // request: as late as possible, to keep the CTAs balanced at the end of
    // the stage, yet ahead of the MMAs (which trail the requests by the ring)
    // enough to stage its B operand while this unit's last pages stream.
    int const pages = u.pages(), claim_page = pages - 1;
    Unit next{0, groups};
    int const expert = group_expert(u.group()), tile = u.tile();
    for (int p = 0; p < pages; ++p, ++page) {
      int const slot = page % kRingSlots, use = page / kRingSlots;
      // The claim's round trip overlaps the slot wait and the page request:
      // its result is consumed only after this page has been requested.
      if (p == claim_page)
        next.ticket = routed + int(atomicAdd(counter, 1u));
      if (page < early) {
        if (p == pages - 1)
          queue_push(i + 1, next.ticket);
        continue;
      }
      if (use > 0)
        wait_bar(bar(kBarEmpty + slot * 8), (use - 1) & 1);
      // The first page after the early pages waits until the first early page
      // has landed, so it does not join their burst and delay every CTA's
      // first page (and first MMAs) behind it.
      if (early > 0 && page == early)
        wait_bar(bar(kBarLoaded), 0);
      uint8_t *const dst = ring_page(slot);
      uint32_t const raw = bar(kBarRaw + slot * 8), loaded = bar(kBarLoaded + slot * 8);
      if (u.fc1()) {
        request_fc1_page(k, expert, tile, p, slot);
      } else {
        // 256 output rows over K384: the SW128 K256 panel and the SW64 K128
        // panel, then the raw 256 x 24-byte scale panel.
        int const row = expert * H + tile * kFc2Rows + p * 256;
        expect_bytes(raw, kPageScales);
        expect_bytes(loaded, kPageValues);
        bulk_load_ef(dst + kPageValues, k.a.routed_fc2_sf + size_t(row) * (I / 16), kPageScales,
                     raw);
        tensor_load2(dst, &k.maps.map[RoutedFc2Full], 0, row, loaded);
        tensor_load2(dst + kFc2PagePanel, &k.maps.map[RoutedFc2K128], 128, row, loaded);
      }
      if (p == claim_page && !next.valid()) {
        *reinterpret_cast<int volatile *>(smem_at<int>(kTail)) = 1;
        prefetch_combine_inputs(k.a, role, routed);
      }
      if (p == pages - 1)
        queue_push(i + 1, next.ticket);
    }
    u = next;
  }
}

// ---- Scale formatters: consumer warps 4-5 each own six K64 scale groups ----
// The raw panel of a page becomes twelve native 32x128b panels (one per
// scale group G); native copies place row l+32j of group G in column 4G+j
// of the slot's weight-scale bank, replicated over the four lane groups.
// FC1 pages: 128 rows x 48 bytes, group G = K64 group G. FC2 pages: 256 rows
// x 24 bytes, group G = (row tile G/6, K64 group G%6), so formatter p owns
// row tile p.
constexpr int kFormatGroups = 12 / kFormatters;
static_assert(kFormatGroups * kFormatters == 12 && kFormatGroups % 2 == 0);
__device__ inline void routed_format(uint32_t tmem, int piece) {
  int const lane = threadIdx.x & 31;
  int page = 0;
  for (int i = 0;; ++i) {
    Unit const u = queue_read(i);
    if (!u.valid())
      break;
    bool const fc1 = u.fc1();
    for (int p = 0; p < u.pages(); ++p, ++page) {
      int const slot = page % kRingSlots, use = page / kRingSlots;
      wait_bar(bar(kBarRaw + slot * 8), use & 1);
      uint8_t const *raw = ring_page(slot) + kPageValues;
      uint32_t w[kFormatGroups][4];
      if (fc1) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          uint2 const *row = reinterpret_cast<uint2 const *>(raw + (lane + j * 32) * 48 +
                                                             piece * 4 * kFormatGroups);
#pragma unroll
          for (int h = 0; h < kFormatGroups / 2; ++h) {
            uint2 const v = row[h];
            w[2 * h][j] = v.x;
            w[2 * h + 1][j] = v.y;
          }
        }
      } else {
#pragma unroll
        for (int q = 0; q < kFormatGroups; ++q) {
          int const group = piece * kFormatGroups + q, rows = (group / 6) * 128, kg = group % 6;
#pragma unroll
          for (int j = 0; j < 4; ++j)
            w[q][j] =
                *reinterpret_cast<uint32_t const *>(raw + (rows + lane + j * 32) * 24 + kg * 4);
        }
      }
      // This warp's copies of the slot's previous page have retired.
      if (use > 0)
        wait_bar(bar(kBarScaled + slot * 8), (use - 1) & 1);
      uint8_t *native =
          dynamic_smem() + kNative + slot * kNativeBytes + piece * kFormatGroups * 512;
#pragma unroll
      for (int q = 0; q < kFormatGroups; ++q)
        *reinterpret_cast<uint4 *>(native + q * 512 + lane * 16) =
            make_uint4(w[q][0], w[q][1], w[q][2], w[q][3]);
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      __syncwarp();
      if (elect_one()) {
        fence_after();
#pragma unroll
        for (int q = 0; q < kFormatGroups; ++q)
          copy_scales(tmem + kSfaBank + slot * 48 + (piece * kFormatGroups + q) * 4,
                      scale_desc(native + q * 512));
        // Every slice commits once per page.
        commit(bar(kBarScaled + slot * 8));
      }
      __syncwarp();
    }
  }
}

// ---- MMA issuer: one elected thread of producer warp 1 ----
// Every accumulator covers its full K in increasing K64 order, exactly the
// b1 kernel's per-column instruction sequence. An FC1 unit uses
// accumulator 0 of its buffer; FC2 page p, row tile r uses accumulator 2p+r.
// FC1 unit f waits for B half 0 before its page 0 and half 1 before page 4,
// and releases each half once that half's MMAs retire. FC2 unit s uses B
// buffer s & 1.
__device__ inline void routed_issue(uint32_t tmem) {
  uint8_t *const smem = dynamic_smem();
  int page = 0, f = 0, s = 0;
  for (int i = 0;; ++i) {
    Unit const u = queue_read(i, true);
    if (!u.valid())
      break;
    bool const fc1 = u.fc1();
    int const buffer = i & 1, b = s & 1;
    if (i >= 2)
      wait_bar(bar(kBarAccFree + buffer * 8), ((i >> 1) - 1) & 1);
    if (!fc1) {
      wait_bar(bar(kBarFc2B + b * 8), (s >> 1) & 1);
      wait_bar(bar(kBarFc2Copy + b * 8), (s >> 1) & 1);
    }
    fence_after();
    uint32_t const acc = tmem + kAcc + buffer * kAccBuffer;
    for (int p = 0; p < u.pages(); ++p, ++page) {
      int const slot = page % kRingSlots, use = page / kRingSlots;
      if (fc1 && (p & 3) == 0)
        wait_bar(bar(kBarB + (p >> 2) * 8), f & 1);
      wait_bar(bar(kBarLoaded + slot * 8), use & 1);
      wait_bar(bar(kBarScaled + slot * 8), use & 1);
      fence_after();
      uint8_t const *values = ring_page(slot);
      uint32_t const sfa = tmem + kSfaBank + slot * 48;
      if (fc1) {
#pragma unroll
        for (int q = 0; q < 12; ++q) {
          uint64_t const a = value_desc_sbo(values + (q / 4) * 1024, 3 * 1024) + (q & 3) * 2;
          uint64_t const bd = column_desc(smem + kFc1Input) + uint64_t(p * 12 + q) * 16;
          mma_nvf4_n8(acc, a, bd, sfa + 4 * q, tmem + kFc1Sfb + 2 * (p * 12 + q), p != 0 || q != 0);
        }
      } else {
        // The page's two row tiles are independent accumulator chains: their
        // MMAs alternate so consecutive MMAs never depend on each other (each
        // accumulator still sees its K64 steps in increasing order).
#pragma unroll
        for (int q = 0; q < 6; ++q) {
          uint64_t const bd =
              column_desc(smem + kFc2Input + b * kFc2InputStride) + uint64_t(q) * 16;
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            uint32_t const d = acc + (2 * p + r) * kChunk;
            uint64_t const a =
                q < 4 ? value_desc(values + r * 16384) + q * 2
                      : value_desc_sw64(values + kFc2PagePanel + r * 8192) + (q - 4) * 2;
            mma_nvf4_n8(d, a, bd, sfa + 4 * (6 * r + q), tmem + kFc2Sfb + kFc2SfbStride * b + 2 * q,
                        q != 0);
          }
        }
      }
      commit(bar(kBarEmpty + slot * 8));
      if (fc1 && (p & 3) == 3)
        commit(bar(kBarBFree + (p >> 2) * 8));
    }
    if (fc1) {
      ++f;
    } else {
      commit(bar(kBarFc2Free + b * 8));
      ++s;
    }
    commit(bar(kBarAccFull + buffer * 8));
  }
}
} // namespace mega_moe_b3_4::kernels
