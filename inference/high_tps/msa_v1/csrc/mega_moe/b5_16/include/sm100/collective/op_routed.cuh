#pragma once
#include "include/sm100/collective/op_input_pack.cuh"
#include "include/sm100/collective/op_router.cuh"
#include "include/sm100/common/tc.cuh"
#include "include/sm100/common/tma.cuh"

namespace mega_moe_b5_16::kernels {
// Dynamic stage-2 schedule. The call's work units are numbered by tickets:
// tickets [0, 6G) are FC1 units (group-major, 6 tiles per group), tickets
// [6G, 14G) FC2 units (group-major, 8 units per group), larger tickets end a
// CTA's stage 2. A CTA's producer thread claims tickets from one per-call
// counter, one unit ahead of the unit it streams, and publishes them in
// order through the unit queue. Every FC1 ticket is claimed before any FC2
// ticket, so a CTA's units are its FC1 units, then its FC2 units, and a CTA
// that waits on FC1 publications (staging an FC2 B operand) has drained all
// of its own FC1 units first.
// A unit as published in the queue: the producer decodes its ticket once
// (bit 31: past the end of the stream; bit 30: FC1; bits 16..23: group;
// bits 8..11: tile; bits 0..7: the group's width), so the readers unpack it
// with shifts instead of dividing the ticket and looking the width up.
struct Unit {
  int code;
  __device__ bool valid() const { return code >= 0; }
  __device__ bool fc1() const { return ((code >> 30) & 1) != 0; }
  __device__ int group() const { return (code >> 16) & 0xff; }
  __device__ int tile() const { return (code >> 8) & 0xf; }
  __device__ int width() const { return code & 0xff; }
  __device__ int pages() const { return fc1() ? kFc1UnitPages : kFc2UnitPages; }
};
static_assert(kMaxGroups <= 256 && kFc2Units <= 16 && kMaxWidth < 256);
__device__ __forceinline__ Unit decode_unit(int ticket, int groups) {
  if (ticket >= groups * (kFc1Units + kFc2Units))
    return {int(0x80000000u)};
  bool const fc1 = ticket < groups * kFc1Units;
  int const x = fc1 ? ticket : ticket - groups * kFc1Units;
  // Constant divisors on both paths (no runtime division); groups are
  // numbered in their claim order (build_groups), so the position is the
  // group.
  int const g = fc1 ? x / kFc1Units : x / kFc2Units;
  int const tile = x - g * (fc1 ? kFc1Units : kFc2Units);
  return {(int(fc1) << 30) | (g << 16) | (tile << 8) | group_n(g)};
}
__device__ __forceinline__ uint32_t *work_counter(Args const &a, uint32_t parity) {
  return reinterpret_cast<uint32_t *>(arena(a) + kWorkCounter + 16 * parity);
}
// Queue entry i, read by every lane of a reader warp (or by the MMA issuer
// thread alone, single = true); lane 0 releases the entry.
__device__ __forceinline__ Unit queue_read(int i, bool single = false) {
  int const slot = i % kQueueDepth;
  wait_bar(bar(kBarUnitFull + slot * 8), (i / kQueueDepth) & 1);
  int const code = *reinterpret_cast<int volatile *>(smem_at<int>(kUnitQueue) + slot);
  if (!single)
    __syncwarp();
  if (single || (threadIdx.x & 31) == 0)
    arrive_bar(bar(kBarUnitEmpty + slot * 8));
  return {code};
}
__device__ __forceinline__ void queue_push(int i, int code) {
  int const slot = i % kQueueDepth;
  if (i >= kQueueDepth)
    wait_bar(bar(kBarUnitEmpty + slot * 8), ((i / kQueueDepth) - 1) & 1);
  *reinterpret_cast<int volatile *>(smem_at<int>(kUnitQueue) + slot) = code;
  arrive_bar(bar(kBarUnitFull + slot * 8));
}

__device__ __forceinline__ uint8_t *mid(Args const &a, int g) {
  return arena(a) + kMid + size_t(g) * kMidGroup;
}
// Publication flag of FC1 tile `tile` of group g (one line per group).
__device__ __forceinline__ uint32_t *mid_flag(Args const &a, int g, int tile) {
  return reinterpret_cast<uint32_t *>(arena(a) + kMidFlags + size_t(g) * kMidFlagLine +
                                      size_t(tile) * 16);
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

// The third page of the CTA's first unit when its first kEarlyPages pages are
// early: once those have landed (never ahead of them) and only while stage 2
// has not started (the producer has not claimed it), so it streams while the
// HBM idles between the early pages and the first stage-2 requests.
__device__ __noinline__ void request_third_page(KernelArgs const &k, int role) {
  int volatile *const claim = smem_at<int>(kThirdPage);
  uint32_t const landed = bar(kBarLoaded + (kEarlyPages - 1) * 8);
  for (;;) {
    if (*claim != 0)
      return;
    uint32_t done;
    asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.acquire.cta.shared::cta.b64 p,[%1],0; "
                 "selp.u32 %0, 1, 0, p; }"
                 : "=r"(done)
                 : "r"(landed)
                 : "memory");
    if (done)
      break;
    __nanosleep(64);
  }
  if (atomicCAS(smem_at<int>(kThirdPage), 0, 1) == 0)
    request_fc1_page(k, group_expert(role / kFc1Units), role % kFc1Units, kEarlyPages, kEarlyPages);
}

// The combine inputs of this CTA, prefetched into L2 once the CTA's stage 2
// is ending (the producer has claimed past the last unit): the shared
// partial rows its pushers read (segments role, role + R, ...) and the
// residual rows its receives read (this group's received segments m = role +
// share R + 3 R k, received_segment's numbering: on group 1 the received
// segments are not the pushed ones), both last touched long before (or never)
// in this call, so the final pushes and receives do not wait on HBM. Calls of
// more than kClaimTokens tokens claim their receives dynamically: there, the
// residual rows of the pushed segments' own tokens.
__device__ inline void prefetch_combine_inputs(Args const &a, int role, int routed) {
  int const own = own_group(a), first = group_begin(a, own), n = group_end(a, own) - first;
  bool const claimed = a.tokens > kClaimTokens;
  uint64_t const policy = last_use_policy();
  auto residual = [&](int t, int u) {
    asm volatile("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0],%1,%2;" ::"l"(
                     a.attention_residual + size_t(t - first) * H + size_t(u) * kFc2Rows),
                 "r"(kFc2Rows * 2), "l"(policy)
                 : "memory");
  };
  for (int segment = role; segment < kFc2Units * a.tokens; segment += routed) {
    int const t = segment / kFc2Units, u = segment % kFc2Units;
    asm volatile("cp.async.bulk.prefetch.L2.global [%0],%1;" ::"l"(
                     arena(a) + kSharedPartials + (size_t(t) * H + size_t(u) * kFc2Rows) * 2),
                 "r"(kFc2Rows * 2)
                 : "memory");
    if (claimed && token_group(a, t) == own)
      residual(t, u);
  }
  if (!claimed)
    for (int m = role; m < kFc2Units * n; m += routed) {
      int const segment = received_segment(a, first, n, m);
      residual(segment / kFc2Units, segment % kFc2Units);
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
  Unit u = decode_unit(role, groups);
  queue_push(0, u.code);
  // The first pages of a claim-prefix first unit were requested early (and
  // the third, if consumer warp 7 requested it before stage 2: calls of more
  // than kThirdPageTokens tokens only, so smaller calls skip the claim).
  int const early =
      role < kFc1Units * own_groups()
          ? (k.a.tokens > kThirdPageTokens && atomicCAS(smem_at<int>(kThirdPage), 0, 2) == 1
                 ? kEarlyPages + 1
                 : kEarlyPages)
          : 0;
  int page = 0;
  for (int i = 0; u.valid(); ++i) {
    // The next unit is claimed and published with this unit's last page
    // request: as late as possible, to keep the CTAs balanced at the end of
    // the stage, yet ahead of the MMAs (which trail the requests by the ring)
    // enough to stage its B operand while this unit's last pages stream.
    int const pages = u.pages(), claim_page = pages - 1;
    Unit next{0};
    int const expert = group_expert(u.group()), tile = u.tile();
    // The claim's atomic is issued with the claim page, but its result is
    // first used after that page's request: the request (which waits for its
    // ring slot) is never held behind the counter's round trip.
    uint32_t ticket = 0;
    for (int p = 0; p < pages; ++p, ++page) {
      int const slot = page % kRingSlots, use = page / kRingSlots;
      if (p == claim_page)
        ticket = atomicAdd(counter, 1u);
      if (page >= early) {
        if (use > 0)
          wait_bar(bar(kBarEmpty + slot * 8), (use - 1) & 1);
        // At most kInFlightPages of this CTA's pages requested and not yet
        // landed (past its first ring of pages): page - kInFlightPages has
        // landed. The stream stays at HBM speed with fewer bytes queued, so
        // the latency-bound polls, records and B staging of the call do not
        // wait behind a full ring of outstanding pages on every CTA. An FC1
        // unit's odd page follows its even page without that wait (its ring
        // slot permitting): the pair reads 768 adjacent bytes of each weight
        // row, requested together rather than a page apart, so the DRAM
        // serves both halves of a row's span from one open row.
        if (page >= kRingSlots && !(u.fc1() && (p & 1))) {
          int const landed = page - kInFlightPages;
          wait_bar(bar(kBarLoaded + (landed % kRingSlots) * 8), (landed / kRingSlots) & 1);
        }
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
      }
      if (p == pages - 1) {
        next = decode_unit(routed + int(ticket), groups);
        if (!next.valid())
          *reinterpret_cast<int volatile *>(smem_at<int>(kTail)) = 1;
        queue_push(i + 1, next.code);
        // The combine inputs follow the CTA's last weight-page request on the
        // copy engine (never ahead of it).
        if (!next.valid())
          prefetch_combine_inputs(k.a, role, routed);
      }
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
// row tile p. The native panels overwrite the raw panel in place (native
// panel G at byte 512 G of it): both warps read all of their raw words, then
// meet at a 64-thread barrier before either stores.
constexpr int kFormatGroups = 12 / kFormatters;
static_assert(kFormatGroups * kFormatters == 12 && kFormatGroups % 2 == 0);
__device__ __forceinline__ void formatter_sync() {
  asm volatile("bar.sync 4,%0;" ::"n"(32 * kFormatters) : "memory");
}
// One page of ring slot `slot` (its use-th page).
__device__ __forceinline__ void format_page(bool fc1, int slot, int use, int piece, uint32_t tmem) {
  int const lane = threadIdx.x & 31;
  wait_bar(bar(kBarRaw + slot * 8), use & 1);
  uint8_t const *raw = ring_page(slot) + kPageValues;
  uint32_t w[kFormatGroups][4];
  if (fc1) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      uint2 const *row =
          reinterpret_cast<uint2 const *>(raw + (lane + j * 32) * 48 + piece * 4 * kFormatGroups);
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
        w[q][j] = *reinterpret_cast<uint32_t const *>(raw + (rows + lane + j * 32) * 24 + kg * 4);
    }
  }
  // This warp's copies of the slot's previous page have retired.
  if (use > 0)
    wait_bar(bar(kBarScaled + slot * 8), (use - 1) & 1);
  // Both formatter warps hold their raw words: the panel is dead.
  formatter_sync();
  uint8_t *native = ring_page(slot) + kPageValues + piece * kFormatGroups * 512;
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
// The first `pre` pages of the CTA's first unit (its early pages, FC1) are
// formatted before stage 2 (warm start: they land before the group tables
// are complete); the loop continues with the next page.
__device__ inline void routed_format(uint32_t tmem, int piece, int pre) {
  int page = pre;
  for (int i = 0;; ++i) {
    Unit const u = queue_read(i);
    if (!u.valid())
      break;
    bool const fc1 = u.fc1();
#pragma unroll 1
    for (int p = i == 0 ? pre : 0; p < u.pages(); ++p, ++page)
      format_page(fc1, page % kRingSlots, page / kRingSlots, piece, tmem);
  }
}

// ---- Per-unit bookkeeping shared by the MMA issuer and the epilogue ----
// Width N of a unit = its group's bucket. FC1 B chunks: an N8 FC1 unit takes
// two (its K halves, four pages each), an N16 FC1 unit four (K quarters, two
// pages each), an N32 FC1 unit eight (K eighths, one page each); chunk c of
// the CTA's sequence is in B buffer c % kFc1Buffers (phase (c / kFc1Buffers)
// & 1). Accumulators: a unit takes buffer nb (alternating), a wide (N16
// or N32) FC2 unit both buffers as one (buffer base 0), after which the
// alternation restarts at 0. Both sides advance the same counters per unit,
// so their barrier phases agree.
struct Acct {
  int nb = 0, uses[2] = {0, 0}, chunk = 0;
  __device__ int width(Unit const &u) const { return u.width(); }
  __device__ bool wide_fc2(Unit const &u) const { return !u.fc1() && width(u) > kChunk; }
  __device__ int chunks(Unit const &u) const { return fc1_chunks(width(u)); }
  __device__ int base(Unit const &u) const { return wide_fc2(u) ? 0 : nb; }
  __device__ int mask(Unit const &u) const { return wide_fc2(u) ? 3 : 1 << nb; }
  // After a unit: count the buffer uses, advance the alternation and chunks.
  __device__ void advance(Unit const &u) {
    int const m = mask(u);
    for (int b = 0; b < 2; ++b)
      uses[b] += (m >> b) & 1;
    if (u.fc1())
      chunk += chunks(u);
    nb = wide_fc2(u) ? 0 : nb ^ 1;
  }
};

// One page's MMAs of an FC1 (B chunk buffer qb) or FC2 (B buffer b) unit of width n.
// One copy for every width: n only selects the FC1 B descriptor of the page,
// the accumulator stride and the instruction descriptor's N field.
__device__ __forceinline__ void issue_page(uint8_t *smem, uint8_t const *values, uint32_t sfa,
                                           uint32_t tmem, uint32_t acc, bool fc1, int p, int qb,
                                           int b, int n) {
  if (fc1) {
    // Page p's chunk is in buffer qb. N8: page p is the (p % 4)-th page of
    // half p / 4; N16: the (p % 2)-th page of quarter p / 2 (two column
    // blocks); N32: page p is eighth p (four column blocks).
    uint8_t *const input = smem + kFc1Input + qb * kFc1QuarterBytes;
    uint64_t const b0 = n == kChunk   ? column_desc(input) + uint64_t((p % 4) * 12) * 16
                        : n == kWideN ? column_desc_blocks(input, fc1_block(kWideN)) +
                                            uint64_t((p % kFc1QuarterPages) * 12) * 16
                                      : column_desc_blocks(input, fc1_block(kMaxWidth));
#pragma unroll
    for (int q = 0; q < 12; ++q) {
      uint64_t const a = value_desc_sbo(values + (q / 4) * 1024, 3 * 1024) + (q & 3) * 2;
      mma_nvf4(acc, a, b0 + uint64_t(q) * 16, sfa + 4 * q, tmem + kFc1Sfb + 2 * (p * 12 + q),
               p != 0 || q != 0, n);
    }
  } else {
    // The page's two row tiles are independent accumulator chains: their
    // MMAs alternate so consecutive MMAs never depend on each other (each
    // accumulator still sees its K64 steps in increasing order).
#pragma unroll
    for (int q = 0; q < 6; ++q) {
      uint64_t const bd =
          column_desc_blocks(smem + kFc2Input + b * kFc2InputStride, kFc2Block) + uint64_t(q) * 16;
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        uint32_t const d = acc + (2 * p + r) * n;
        uint64_t const a = q < 4 ? value_desc(values + r * 16384) + q * 2
                                 : value_desc_sw64(values + kFc2PagePanel + r * 8192) + (q - 4) * 2;
        mma_nvf4(d, a, bd, sfa + 4 * (6 * r + q), tmem + kFc2Sfb + kFc2SfbStride * b + 2 * q,
                 q != 0, n);
      }
    }
  }
}

// ---- MMA issuer: one elected thread of producer warp 1 ----
// Every accumulator covers its full K in increasing K64 order, exactly the
// b1 kernel's per-column instruction sequence. An FC1 unit uses
// accumulator 0 of its buffer (N columns); FC2 page p, row tile r uses
// accumulator 2p+r (N columns each). FC1 B chunk c is waited for before its
// first page and released once its pages' MMAs retire. FC2 unit s uses B
// buffer s & 1.
__device__ inline void routed_issue(uint32_t tmem) {
  uint8_t *const smem = dynamic_smem();
  int page = 0, s = 0;
  Acct acct;
  for (int i = 0;; ++i) {
    Unit const u = queue_read(i, true);
    if (!u.valid())
      break;
    bool const fc1 = u.fc1();
    int const b = s & 1, n = acct.width(u), mask = acct.mask(u);
    // Pages per FC1 B chunk as a shift (N8: 4, N16: 2, N32: 1 page).
    int const chunk_shift = n == kChunk ? 2 : n == kWideN ? 1 : 0;
    int const chunk_mask = (1 << chunk_shift) - 1;
#pragma unroll
    for (int x = 0; x < 2; ++x)
      if (((mask >> x) & 1) && acct.uses[x] > 0)
        wait_bar(bar(kBarAccFree + x * 8), (acct.uses[x] - 1) & 1);
    if (!fc1) {
      wait_bar(bar(kBarFc2B + b * 8), (s >> 1) & 1);
      wait_bar(bar(kBarFc2Copy + b * 8), (s >> 1) & 1);
    }
    fence_after();
    uint32_t const acc = tmem + kAcc + acct.base(u) * kAccBuffer;
    for (int p = 0; p < u.pages(); ++p, ++page) {
      int const slot = page % kRingSlots, use = page / kRingSlots;
      int const chunk = acct.chunk + (p >> chunk_shift), qb = chunk % kFc1Buffers;
      if (fc1 && (p & chunk_mask) == 0)
        wait_bar(bar(kBarB + qb * 8), (chunk / kFc1Buffers) & 1);
      wait_bar(bar(kBarLoaded + slot * 8), use & 1);
      wait_bar(bar(kBarScaled + slot * 8), use & 1);
      fence_after();
      uint8_t const *values = ring_page(slot);
      uint32_t const sfa = tmem + kSfaBank + slot * 48;
      issue_page(smem, values, sfa, tmem, acc, fc1, p, qb, b, n);
      commit(bar(kBarEmpty + slot * 8));
      if (fc1 && (p & chunk_mask) == chunk_mask)
        commit(bar(kBarBFree + qb * 8));
    }
    if (!fc1) {
      commit(bar(kBarFc2Free + b * 8));
      ++s;
    }
#pragma unroll
    for (int x = 0; x < 2; ++x)
      if ((mask >> x) & 1)
        commit(bar(kBarAccFull + x * 8));
    acct.advance(u);
  }
}
} // namespace mega_moe_b5_16::kernels
