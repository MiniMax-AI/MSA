#include <cuda.h>
#include <cuda_runtime.h>

#include "include/sm100/common/device.cuh"
#include "src/mega_dense_mlp_kernel.hpp"

namespace DENSE_NS::kernels {
namespace {

// The call's layout: tokens of group g start at first(g); padded is the MMA N (a multiple of 16)
// and the row count of every input and intermediate box; slots is the depth of the FC1 input ring.
struct Layout {
  int n[GROUPS], tokens, padded, group, rows, slots, mslots;
  // FC1 runs swap-AB (the padded call tokens are the M128 rows, the unit's 64 gate and up rows the
  // N) above 64 padded tokens: the MMA N drops from the token count to 64; the per-element K chain
  // is unchanged.
  int swap;
  __device__ int first(int g) const { return g ? Q * n[0] : 0; }
};
__device__ __forceinline__ Layout layout_of(Args const &a) {
  Layout l;
  l.n[0] = a.requests[0];
  l.n[1] = a.requests[1];
  l.tokens = Q * (l.n[0] + l.n[1]);
  l.padded = (l.tokens + 15) / 16 * 16;
  l.group = a.rank / GROUP_RANKS;
  l.rows = Q * (l.group ? l.n[1] : l.n[0]);
  l.swap = l.padded > 2 * kChannels;
  // Swap-AB: the M128 window of an input slot reads 128 - padded rows past it (unused token rows),
  // so the last slot keeps that much ring behind it.
  l.slots = min(kMaxSlots, (kRingBytes - (l.swap ? (128 - l.padded) * 128 : 0)) / (l.padded * 128));
  l.mslots = min(kFc2Panels, (kMRingBytes - TCAP * 128) / (l.padded * 128 + 1024) + 1);
  return l;
}
// K split s owns items [share(count, s), share(count, s + 1)) of a reduction (contiguous thirds).
__device__ __forceinline__ int share(int count, int split) { return count * split / kSplits; }

// UE8M0 code of token t, K32 group k of the input, in the TMEM copy layout of its K128 page.
__device__ __forceinline__ size_t input_scale_offset(int t, int k) {
  return kInputScale + size_t(k >> 2) * 512 + (t & 31) * 16 + (t >> 5) * 4 + (k & 3);
}

// ----- entry: this group's rows to MXFP8, plain into this rank's arena and as complemented words
// into the peer's (rank ^ 4); then the peer group's rows of the same tasks from the words the peer
// stores here ----- A warp task is 256 columns of one row: lane j quantizes columns 8 j..8 j+7,
// four lanes one 32-column group (the group amax is the shared expert's: fmaxf semantics, NaN
// excluded). A warp's tasks (at most three) load their rows together. CTA b of both ranks handles
// the same task numbers, so each CTA first stores what the peer's CTA b polls. The record region of
// the call's parity was zeroed back by this CTA two calls ago, and the peer writes it only after
// this rank's previous call completed (its previous call needed this rank's partials).
__device__ __forceinline__ size_t input_record_offset(uint32_t parity, int i, int segment) {
  return kInputRec + parity * kInputRecParity +
         (size_t(i) * kSegments + segment) * kSegmentWords * 8;
}
__device__ __forceinline__ void store_word_sys(uint64_t *p, uint64_t w) {
  asm volatile("st.relaxed.sys.global.b64 [%0],%1;" ::"l"(p), "l"(w) : "memory");
}
__device__ void pack_input(KernelArgs const &kargs, Layout const &l, int tid) {
  Args const &a = kargs.a;
  int const warp = tid >> 5, lane = tid & 31;
  constexpr int kStride = kGrid * (kConsumers / 32), kMaxTasks = 3;
  static_assert(kMaxTasks * kStride >= (TCAP - Q) * kSegments);
  // Task 8 b + warp + kStride r: segment 8 (b % 3) + warp, i.e. split b % 3's K range, for every
  // round.
  static_assert(kStride % kSegments == 0 && kConsumers / 32 * kSplits == kSegments &&
                kFc1Pages * 128 == 8 * kSegment);
  uint8_t *const local = own_arena(a), *const peer = a.arena[a.rank ^ GROUP_RANKS];
  uint32_t const parity = (load_relaxed_gpu(line(local, kGenerations, int(blockIdx.x))) + 1u) & 1u;
  int const tasks = l.rows * kSegments, task0 = int(blockIdx.x) * (kConsumers / 32) + warp;
  uint4 raw[kMaxTasks];
#pragma unroll
  for (int r = 0; r < kMaxTasks; ++r) {
    int const task = task0 + r * kStride;
    if (task < tasks) {
      int const i = task / kSegments, column = (task % kSegments) * kSegment + 8 * lane;
      raw[r] = *reinterpret_cast<uint4 const *>(a.post_attention_norm + size_t(i) * H + column);
    }
  }
  // The second half of the FC1 weight stream waits for the rows (named barrier 5 with producer warp
  // 11): the latency-critical row loads do not queue behind the whole stream.
  asm volatile("bar.arrive 5,%0;" ::"n"(kConsumers + 32), "r"(task0 < tasks ? raw[0].x : 0u)
               : "memory");
#pragma unroll 1
  for (int r = 0; r < kMaxTasks; ++r) {
    int const task = task0 + r * kStride;
    if (task >= tasks)
      break;
    int const i = task / kSegments, segment = task % kSegments,
              column = segment * kSegment + 8 * lane;
    uint4 const bits = r == 0 ? raw[0] : r == 1 ? raw[1] : raw[2];
    uint32_t const w[4] = {bits.x, bits.y, bits.z, bits.w};
    float v[8];
    int ordered = -1; // as the warp-wide group amax: -1 only when every value of the group is NaN
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      v[2 * k] = m3::from_bits((w[k] & 0xffffu) << 16);
      v[2 * k + 1] = m3::from_bits(w[k] & 0xffff0000u);
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      int const magnitude = __float_as_int(fabsf(v[k]));
      ordered = max(ordered, magnitude > 0x7f800000 ? -1 : magnitude);
    }
    ordered = max(ordered, __shfl_xor_sync(0xffffffffu, ordered, 1));
    ordered = max(ordered, __shfl_xor_sync(0xffffffffu, ordered, 2));
    uint8_t const scale = m3::ue8m0_up(__int_as_float(ordered) * (1.f / 448.f));
    float const inverse = m3::input_inv_scale(scale);
    uint32_t lo = 0, hi = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      lo |= uint32_t(m3::to_e4m3(v[k] * inverse)) << (8 * k);
      hi |= uint32_t(m3::to_e4m3(v[4 + k] * inverse)) << (8 * k);
    }
    uint64_t const codes = canonical_e4m3x8(uint64_t(lo) | (uint64_t(hi) << 32));
    // The segment's eight UE8M0 codes (lane 4 k holds group k's), never 0xff: their complement is
    // never zero.
    uint64_t scales = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k)
      scales |= uint64_t(__shfl_sync(0xffffffffu, uint32_t(scale), 4 * k)) << (8 * k);
    // The peer's record first (the peer's FC1 waits for it), then this rank's plain copy.
    uint64_t *const record_words =
        reinterpret_cast<uint64_t *>(peer + input_record_offset(parity, i, segment));
    store_word_sys(record_words + lane, ~codes);
    if (lane == 0)
      store_word_sys(record_words + 32, ~scales);
    int const token = l.first(l.group) + i;
    *reinterpret_cast<uint64_t *>(local + kInput + size_t(token) * H + column) = codes;
    if ((lane & 3) == 0)
      local[input_scale_offset(token, column / 32)] = scale;
  }
  // The peer group's rows of the same task numbers: lane j's word and the segment's scale word,
  // polled until nonzero, then zeroed back (after every lane read the shared scale word).
  int const other = l.group ^ 1, other_tasks = Q * (other ? l.n[1] : l.n[0]) * kSegments;
  auto address = [&](int k) {
    int const task = min(task0 + (k >> 1) * kStride, other_tasks - 1);
    uint64_t *const record_words = reinterpret_cast<uint64_t *>(
        local + input_record_offset(parity, task / kSegments, task % kSegments));
    return record_words + ((k & 1) ? 32 : lane);
  };
  uint64_t rec[2 * kMaxTasks];
#pragma unroll
  for (int k = 0; k < 2 * kMaxTasks; ++k)
    rec[k] = task0 + (k >> 1) * kStride < other_tasks ? load_record_sys(address(k)) : 1ull;
  settle_nonzero(rec, [&](int k) { return load_record_sys(address(k)); }, 32);
  __syncwarp();
#pragma unroll
  for (int r = 0; r < kMaxTasks; ++r) {
    int const task = task0 + r * kStride;
    if (task >= other_tasks)
      break;
    int const i = task / kSegments, column = (task % kSegments) * kSegment + 8 * lane;
    int const token = l.first(other) + i;
    *reinterpret_cast<uint64_t *>(local + kInput + size_t(token) * H + column) = ~rec[2 * r];
    if ((lane & 3) == 0)
      local[input_scale_offset(token, column / 32)] = uint8_t(~rec[2 * r + 1] >> (8 * (lane >> 2)));
  }
  // The rows are read by tensor copies (async proxy) of other CTAs: each writer orders its own
  // generic stores above before them with the proxy fence below (the reader fences again after its
  // acquire of the counter, before its first copy). CTA b's tasks cover the K range of split b % 3
  // only (segment = (8 b + warp) % 24), so one GPU-scope counter per split gathers its kGrid / 3
  // CTAs.
  asm volatile("fence.proxy.async.global;" ::: "memory");
  consumer_sync();
  if (tid == 0)
    asm volatile("red.release.gpu.global.add.u32 [%0],1;" ::"l"(
                     line(local, kInputCount, int(blockIdx.x) % kSplits))
                 : "memory");
  // The zero-backs (every lane read its words and the shared scale word before the CTA barrier)
  // follow the publication: they complete within this call, and the peer writes this parity's
  // region again only two calls later.
#pragma unroll
  for (int r = 0; r < kMaxTasks; ++r) {
    if (task0 + r * kStride >= other_tasks)
      break;
    store_word_sys(address(2 * r),
                   0ull); // .sys: morally strong with the peer's next store of this word
    if (lane == 0)
      store_word_sys(address(2 * r + 1), 0ull);
  }
}

__device__ __forceinline__ void wait_input(Args const &a, int split, uint32_t generation) {
  wait_gpu(line(own_arena(a), kInputCount, split), uint32_t(kGrid / kSplits) * generation);
}

// ----- FC1 producers -----
// Producer thread 64 (not the thread that issued the weight copies at entry): the split's sixteen
// input-scale panels (one bulk copy), then the input pages (padded rows) through the ring. The rows
// were written by generic stores of other CTAs (and of the peer rank): the proxy fence after the
// acquire orders them before the copies.
__device__ void produce_fc1_inputs(KernelArgs const &k, Layout const &l, uint8_t *smem, int unit,
                                   int split, uint32_t generation) {
  wait_input(k.a, split, generation);
  asm volatile("fence.proxy.async.global;" ::: "memory");
  uint32_t const sf_full = smem_address(smem + kBarSfFull);
  expect_bytes(sf_full, kFc1Pages * 512);
  bulk_load(smem + kSfbStage, own_arena(k.a) + kInputScale + size_t(kFc1Pages * split) * 512,
            kFc1Pages * 512, sf_full);
  uint32_t const full = smem_address(smem + kBarBFull), empty = smem_address(smem + kBarBEmpty);
  uint32_t const page_bytes = uint32_t(l.padded) * 128;
  int slot = 0, use = 0;
#pragma unroll 1
  for (int page = 0; page < kFc1Pages; ++page) {
    wait_bar(empty + 8 * slot, (use & 1) ^ 1);
    expect_bytes(full + 8 * slot, page_bytes);
    tma_load_3d(smem + kBRing + slot * page_bytes, &k.maps.map[InputValue], 0, 0,
                kFc1Pages * split + page, full + 8 * slot);
    if (++slot == l.slots) {
      slot = 0;
      ++use;
    }
  }
  // The last release of each slot (the tcgen05.commit after its last page, which no load waits for)
  // is waited too, so that every committed phase is waited in order and none is in flight at exit.
  // Slot s is released (kFc1Pages - 1 - s) / slots + 1 times; after the wait before its last load
  // the barrier is in the phase of that last release or in the next one, and no later release
  // exists.
  for (int s = 0; s < l.slots; ++s)
    wait_bar(empty + 8 * s, uint32_t((kFc1Pages - 1 - s) / l.slots) & 1u);
}

// Warp 1: the unit's FC1 weight scales, the native 32x128b panel of each page (row r's four K32
// codes at (r & 31) * 16 + (r >> 5) * 4; MMA rows 0..31 the unit's gate rows, 32..63 its up rows),
// staged at entry.
__device__ void stage_fc1_weight_scales(Args const &a, uint8_t *smem, int unit, int split,
                                        int lane) {
  uint4 raw[4][4];
#pragma unroll
  for (int chunk = 0; chunk < 4; ++chunk) {
    int const m = lane + 32 * chunk;
    int const logical = kChannels * unit + (m % kChannels) + (m >= kChannels ? I : 0);
#pragma unroll
    for (int vec = 0; vec < 4; ++vec)
      raw[chunk][vec] =
          m < 2 * kChannels
              ? *reinterpret_cast<uint4 const *>(a.fc1_sf + size_t(logical) * (H / 32) +
                                                 (kFc1Pages * 4) * split + 16 * vec)
              : make_uint4(0, 0, 0, 0);
  }
#pragma unroll
  for (int page = 0; page < kFc1Pages; ++page) {
    uint32_t code[4];
#pragma unroll
    for (int chunk = 0; chunk < 4; ++chunk) {
      uint4 const bits = raw[chunk][page / 4];
      code[chunk] = (page & 3) == 0   ? bits.x
                    : (page & 3) == 1 ? bits.y
                    : (page & 3) == 2 ? bits.z
                                      : bits.w;
    }
    *reinterpret_cast<uint4 *>(smem + kSfaStage + page * 512 + lane * 16) =
        make_uint4(code[0], code[1], code[2], code[3]);
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncwarp();
}
// ... and their copies into TMEM once it is allocated (the tcgen05.commit publishes them on A
// FULL).
__device__ void copy_fc1_weight_scales(uint8_t *smem, uint32_t tmem) {
  if (elect_one()) {
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#pragma unroll
    for (int page = 0; page < kFc1Pages; ++page)
      copy_scales(tmem + kFc1Sfa + 4 * page, scale_desc(smem + kSfaStage + page * 512));
    tc_commit(smem_address(smem + kBarAFull));
  }
  __syncwarp();
}

// ----- FC1 MMA: one issuer, one FP32 accumulator chain in K order -----
__device__ void issue_fc1(Layout const &l, uint8_t *smem, uint32_t tmem) {
  uint32_t const full = smem_address(smem + kBarBFull), empty = smem_address(smem + kBarBEmpty);
  uint32_t const page_bytes = uint32_t(l.padded) * 128;
  wait_bar(smem_address(smem + kBarAFull), 0);
  wait_bar(smem_address(smem + kBarSfFull), 0);
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  int slot = 0, use = 0;
#pragma unroll 1
  for (int page = 0; page < kFc1Pages; ++page) {
    if (page % (kFc1Pages / kWeightBoxes) == 0)
      wait_bar(smem_address(smem + kBarABox) + 8 * (page / (kFc1Pages / kWeightBoxes)), 0);
    wait_bar(full + 8 * slot, use & 1);
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    // The page's input-scale panel into TMEM; a tcgen05.cp precedes the later MMAs of the same
    // thread.
    copy_scales(tmem + kFc1Sfb + 4 * page, scale_desc(smem + kSfbStage + page * 512));
    uint64_t const ad = value_desc(smem + kA + page * kPageBytes),
                   bd = value_desc(smem + kBRing + slot * page_bytes);
    uint32_t const sfa = tmem + kFc1Sfa + 4 * page, sfb = tmem + kFc1Sfb + 4 * page;
    if (!l.swap) {
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        uint32_t const word = uint32_t(kk) << 30;
        mma_mxf8(tmem + kFc1Acc, ad + uint64_t(2 * kk), bd + uint64_t(2 * kk), sfa | word,
                 sfb | word, page != 0 || kk != 0, uint32_t(kk), l.padded);
      }
    } else {
      // Tokens are the MMA rows (input page as A with its scales), the unit's weight rows the N =
      // 64 columns.
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        uint32_t const word = uint32_t(kk) << 30;
        mma_mxf8(tmem + kFc1Acc, bd + uint64_t(2 * kk), ad + uint64_t(2 * kk), sfb | word,
                 sfa | word, page != 0 || kk != 0, uint32_t(kk), 2 * kChannels);
      }
    }
    tc_commit(empty + 8 * slot);
    if (++slot == l.slots) {
      slot = 0;
      ++use;
    }
  }
  tc_commit(smem_address(smem + kBarDone1));
}

// ----- FC1 epilogue: split s reduces, activates and quantizes the call-token pairs [share(P, s),
// share(P, s + 1)) (P = tokens / 2). A split stores its FP32 partials of the other splits' pairs as
// complemented 64-bit words (the pair's two tokens) [unit][writer split][pair][row]; their single
// reader polls them until nonzero and zeroes them back in the same call (the next call's writer
// follows the kernel boundary). Its own pairs go through shared memory (the FC1 input ring, free
// once every FC1 MMA retired; FC2 copies into it wait for the publication). -----
__device__ __forceinline__ uint64_t canonical_f32x2(uint64_t payload) {
  return payload == ~0ull ? 0x7fffffff7fffffffull
                          : payload; // two -NaN partials: the same NaN values
}
__device__ void fc1_epilogue(Args const &a, Layout const &l, uint8_t *smem, uint32_t tmem, int tid,
                             int unit, int split) {
  wait_bar(smem_address(smem + kBarDone1), 0);
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  // Warp w reads TMEM lane quarter w % 4 (quarters 0 and 1: the gate and the up rows), columns of
  // half w / 4.
  int const warp = tid >> 5, q = warp & 3, ch = tid & 31, row = 32 * q + ch, half = warp >> 2;
  uint8_t *const arena = own_arena(a);
  uint64_t *const red =
      reinterpret_cast<uint64_t *>(arena + kRed1) + size_t(unit) * kSplits * (TCAP / 2) * 64;
  uint64_t *const stage = reinterpret_cast<uint64_t *>(smem + kBRing); // own pairs [pair - lo][row]
  int const pairs = l.tokens / 2, lo = share(pairs, split), hi = share(pairs, split + 1);
  // The staged own pairs (slot 0 of the input ring) and, in swap-AB, the eight 32 x 33 FP32 drain
  // tiles behind them lie in input slots that tensor copies wrote and the retired MMAs read
  // (swap-AB: also through the M128 window past a slot). The wait on each such slot's last copy
  // phase (complete before Done1, whose MMAs waited for it) makes those copies visible to this
  // thread, and the proxy fence orders the retired MMA reads before the generic accesses below.
  int const staged_bytes = l.swap ? kSwapTile + 8 * 32 * 33 * 4 : (hi - lo) * 64 * 8;
  for (int s = 0; s < l.slots && s * l.padded * 128 < staged_bytes; ++s)
    wait_bar(smem_address(smem + kBarBFull) + 8 * s, uint32_t((kFc1Pages - 1 - s) / l.slots) & 1u);
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  if (!l.swap && q < 2) {
    // Warp half h drains the 8-column chunks h, h + 2, ... (tokens 8 k .. 8 k + 7 of chunk k): four
    // chunk loads in flight before each wait (one wait for up to 64 tokens, two for 128).
    uint32_t const base = tmem + (uint32_t(q) << 21) + kFc1Acc;
    int const chunks = l.tokens / 8;
#pragma unroll 1
    for (int k0 = half; k0 < chunks; k0 += 8) {
      float v[4][8];
#pragma unroll
      for (int j = 0; j < 4; ++j)
        if (k0 + 2 * j < chunks)
          load_acc8(base + 8 * (k0 + 2 * j), v[j]);
      asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (k0 + 2 * j >= chunks)
          break;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          int const p = 4 * (k0 + 2 * j) + i;
          uint64_t const word = uint64_t(__float_as_uint(v[j][2 * i])) |
                                (uint64_t(__float_as_uint(v[j][2 * i + 1])) << 32);
          if (p >= lo && p < hi)
            stage[(p - lo) * 64 + row] = word;
          else
            store_record_gpu(red + (size_t(split) * (TCAP / 2) + p) * 64 + row,
                             ~canonical_f32x2(word));
        }
      }
    }
  } else if (l.swap && 32 * q < l.tokens) { // warp-uniform
    // Swap-AB: warp w holds tokens 32 (w % 4) + lane (TMEM lane quarter w % 4) and rows 32 (w / 4)
    // .. + 31 (the gate rows for w < 4, the up rows otherwise). The 32 x 32 block goes through a
    // padded shared-memory tile (behind the staged own pairs in the free input ring) so that each
    // pair word store covers 32 consecutive rows.
    float v[4][8];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      load_acc8(tmem + (uint32_t(q) << 21) + kFc1Acc + 32 * half + 8 * j, v[j]);
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    constexpr int kPitch = 33; // floats per token row: conflict-free column writes
    float *const tile = reinterpret_cast<float *>(smem + kBRing + kSwapTile) + warp * 32 * kPitch;
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int i = 0; i < 8; ++i)
        tile[ch * kPitch + 8 * j + i] = v[j][i];
    __syncwarp();
    int const r = 32 * half + ch, pairs_here = min(16, (l.tokens - 32 * q) / 2);
#pragma unroll 4
    for (int k = 0; k < pairs_here; ++k) {
      int const p = 16 * q + k;
      uint64_t const word = uint64_t(__float_as_uint(tile[(2 * k) * kPitch + ch])) |
                            (uint64_t(__float_as_uint(tile[(2 * k + 1) * kPitch + ch])) << 32);
      if (p >= lo && p < hi)
        stage[(p - lo) * 64 + r] = word;
      else
        store_record_gpu(red + (size_t(split) * (TCAP / 2) + p) * 64 + r, ~canonical_f32x2(word));
    }
  }
  consumer_sync();
  // Warp w activates pairs lo + w + 8 r (four per round, the two other splits' gate and up words
  // polled together); lane j owns channel 32 unit + j (one MXFP8 group per token). The split
  // partials add in the fixed order (s0 + s1) + s2.
  constexpr int kWarps = kConsumers / 32, kRound = 4;
  int const other0 = split == 0 ? 1 : 0, other1 = split == 2 ? 1 : 2;
  auto address = [&](int p0, int k) {
    int const r = k >> 2, x = (k >> 1) & 1 ? other1 : other0, p = min(p0 + kWarps * r, hi - 1);
    return red + (size_t(x) * (TCAP / 2) + p) * 64 + 32 * (k & 1) + ch;
  };
#pragma unroll 1
  for (int p0 = lo + warp; p0 < hi; p0 += kWarps * kRound) {
    uint64_t w[kRound * 4];
#pragma unroll
    for (int k = 0; k < kRound * 4; ++k)
      w[k] = p0 + kWarps * (k >> 2) < hi ? load_record_gpu(address(p0, k)) : 1ull;
    settle_nonzero(w, [&](int k) { return load_record_gpu(address(p0, k)); }, 20);
#pragma unroll
    for (int r = 0; r < kRound; ++r) {
      int const p = p0 + kWarps * r;
      if (p >= hi)
        break;
      uint64_t const own_gate = stage[(p - lo) * 64 + ch], own_up = stage[(p - lo) * 64 + 32 + ch];
      uint64_t const gate0 = ~w[4 * r], up0 = ~w[4 * r + 1], gate1 = ~w[4 * r + 2],
                     up1 = ~w[4 * r + 3];
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        auto value = [&](uint64_t word) { return __uint_as_float(uint32_t(word >> (32 * e))); };
        float const g_own = value(own_gate), g0 = value(gate0), g1 = value(gate1);
        float const u_own = value(own_up), u0 = value(up0), u1 = value(up1);
        float const gate = ((split == 0 ? g_own : g0) + (split == 1   ? g_own
                                                         : split == 0 ? g0
                                                                      : g1)) +
                           (split == 2 ? g_own : g1);
        float const up = ((split == 0 ? u_own : u0) + (split == 1   ? u_own
                                                       : split == 0 ? u0
                                                                    : u1)) +
                         (split == 2 ? u_own : u1);
        int const t = 2 * p + e;
        uint8_t code, scale;
        quantize_group(activation(gate, up), code, scale);
        arena[kMid + size_t(t) * I + kChannels * unit + ch] = code;
        if (ch == 0)
          arena[kMidScale + size_t(unit >> 2) * 512 + (t & 31) * 16 + (t >> 5) * 4 + (unit & 3)] =
              scale;
      }
    }
  }
  // The intermediate is read by tensor copies (async proxy) of other CTAs: each writer orders its
  // own generic stores above before them with the .global proxy fence below (the reader fences
  // again after its acquire of the counter). The counter of the unit's K128 panel gathers its four
  // units' three splits.
  asm volatile("fence.proxy.async.global;" ::: "memory");
  // The staged own pairs and the swap-AB drain tiles were written and read through the generic
  // proxy; the FC2 tensor copies (async proxy) overwrite those bytes after the publication below.
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  consumer_sync();
  if (tid == 0) {
    asm volatile("red.release.gpu.global.add.u32 [%0],1;" ::"l"(line(arena, kMidCount, unit / 4))
                 : "memory");
    arrive_bar(smem_address(smem + kBarPublished));
  }
  // The zero-back of the words read above (their next writer is the next call, after this kernel),
  // once the publication was released: the intermediate stores and the release do not wait behind
  // them.
  wait_bar(smem_address(smem + kBarPublished), 0);
#pragma unroll 1
  for (int p0 = lo + warp; p0 < hi; p0 += kWarps * kRound) {
#pragma unroll
    for (int k = 0; k < kRound * 4; ++k)
      if (p0 + kWarps * (k >> 2) < hi)
        store_record_gpu(address(p0, k), 0ull);
  }
}

// ----- FC2 (CTA b < kFc2Tiles, swap-AB: the padded call tokens are the M128 rows, the tile's 48
// output rows N, K = I in twelve K128 panels) ----- Producers: the tile's weight scales into each
// warp's TMEM lane quarter (column 4 p + j, lane L: row 32 j + L's four K32 codes of panel p;
// rows 48.. zero) at once, the weight tile (prefetched into L2) once every FC1 MMA retired, then,
// once every FC1 CTA published its tokens, the intermediate-scale panels and the intermediate
// panels through the ring.
__device__ void produce_fc2(KernelArgs const &k, Layout const &l, uint8_t *smem, uint32_t tmem,
                            int ptid, int tile, uint32_t generation,
                            uint32_t const (&w)[2][kFc2Panels]) {
  Args const &a = k.a;
  __syncwarp();
  uint32_t const sfb = tmem + (uint32_t(ptid / 32) << 21) + kFc2Sfb;
#pragma unroll
  for (int p = 0; p < kFc2Panels; p += 2)
    store_tmem8(sfb + 4 * p, w[0][p], w[1][p], 0u, 0u, w[0][p + 1], w[1][p + 1], 0u, 0u);
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncwarp();
  uint32_t const w2_full = smem_address(smem + kBarW2Full);
  if ((ptid & 31) == 0)
    arrive_bar(w2_full);
  if (ptid >= 32)
    return;
  // The FC2 operands overlay the FC1 ones: nothing is loaded before every FC1 MMA retired. The
  // weight tile (prefetched into L2) overlays the FC1 weight pages only, free once every FC1 MMA
  // retired, so it is copied then; the intermediate ring also overlays the epilogue's staging, so
  // its copies wait for this CTA's publication.
  wait_bar(smem_address(smem + kBarDone1), 0);
  if (ptid == 0) {
    expect_bytes(w2_full, kFc2Panels * kW2PanelBytes);
    tma_load_3d_ef(smem + kW2, &k.maps.map[Fc2Value], 0, kFc2Rows * tile, 0, w2_full);
  }
  wait_bar(smem_address(smem + kBarPublished), 0);
  // Lane p loads panel p (channels 128 p ..) with its scale panel once the panel's twelve FC1 CTAs
  // published it. A round polls the counters of every pending panel together (one acquire load per
  // lane, one L2 round trip) and issues the copies of every panel found ready in that round: a
  // ready panel does not wait for the others (the MMAs consume the panels in order as they land).
  // Panel p uses ring slot p % mslots for the (p / mslots)-th time; mslots >= 6 keeps that use at 0
  // or 1, so its empty-slot wait is never a parity wait two phases ahead. A panel of a reused slot
  // is issued only after every earlier panel: the MMA that frees its slot then depends on issued
  // copies only.
  if (ptid >= kFc2Panels)
    return;
  int const p = ptid, slot = p % l.mslots, use = p / l.mslots;
  uint32_t const full = smem_address(smem + kBarMFull) + 8 * slot,
                 empty = smem_address(smem + kBarMEmpty) + 8 * slot;
  uint32_t const panel_bytes = uint32_t(l.padded) * 128, slot_bytes = panel_bytes + 1024;
  uint32_t const *const counter = line(own_arena(a), kMidCount, p);
  uint32_t const target = uint32_t(4 * kSplits) * generation;
  constexpr unsigned kLanes = (1u << kFc2Panels) - 1;
  unsigned issued = 0; // warp-uniform: the panels whose copies were issued
#pragma unroll 1
  for (;;) {
    bool const ready = !((issued >> p) & 1u) && int32_t(load_acquire_gpu(counter) - target) >= 0;
    unsigned const earlier = (1u << p) - 1;
    bool const go = ready && (p < l.mslots || (issued & earlier) == earlier);
    if (go) {
      // The generic stores of the panel's intermediate and scales (acquired through its counter
      // above) before the copies.
      asm volatile("fence.proxy.async.global;" ::: "memory");
      wait_bar(empty, (use & 1) ^ 1);
      uint8_t *const destination = smem + kMRing + slot * slot_bytes;
      expect_bytes(full, panel_bytes + 512);
      tma_load_3d(destination, &k.maps.map[MidValue], 0, 0, p, full);
      bulk_load(destination + panel_bytes, own_arena(a) + kMidScale + size_t(p) * 512, 512, full);
    }
    unsigned const now = __ballot_sync(kLanes, go);
    issued |= now;
    if (issued == kLanes)
      break;
    if (!now)
      __nanosleep(16);
  }
  // The slot's last user also waits the slot's last release (the tcgen05.commit after that panel's
  // MMAs, which no load waits for), so that no phase is in flight at exit; the barrier is then in
  // that release's phase (use) or in the next one.
  if (p + l.mslots >= kFc2Panels)
    wait_bar(empty, uint32_t(use) & 1u);
}

static_assert((kMRingBytes - TCAP * 128) / (TCAP * 128 + 1024) + 1 >= 6,
              "FC2 ring: at most two uses per slot");

__device__ void issue_fc2(Layout const &l, uint8_t *smem, uint32_t tmem) {
  uint32_t const full = smem_address(smem + kBarMFull), empty = smem_address(smem + kBarMEmpty);
  uint32_t const panel_bytes = uint32_t(l.padded) * 128, slot_bytes = panel_bytes + 1024;
  wait_bar(smem_address(smem + kBarW2Full), 0);
  int slot = 0, use = 0;
#pragma unroll 1
  for (int p = 0; p < kFc2Panels; ++p) {
    wait_bar(full + 8 * slot, use & 1);
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    uint8_t *const source = smem + kMRing + slot * slot_bytes;
    // The panel's token scales into TMEM; the tcgen05.cp precedes the MMAs of the same thread.
    copy_scales(tmem + kFc2Sfa + 4 * p, scale_desc(source + panel_bytes));
    uint64_t const ad = value_desc(source), bd = value_desc(smem + kW2 + p * kW2PanelBytes);
#pragma unroll
    for (int kk = 0; kk < 4; ++kk)
      mma_mxf8(tmem + kFc2Acc, ad + uint64_t(2 * kk), bd + uint64_t(2 * kk), tmem + kFc2Sfa + 4 * p,
               tmem + kFc2Sfb + 4 * p, p != 0 || kk != 0, uint32_t(kk), kFc2Rows);
    tc_commit(empty + 8 * slot);
    if (++slot == l.mslots) {
      slot = 0;
      ++use;
    }
  }
  tc_commit(smem_address(smem + kBarDone2));
}

// Combine words: [parity][tile][sender][word][token of the group]; results
// [parity][tile][word][token]. A word holds four BF16 columns (column 4 w + c in bits 16 c),
// complemented. Every word a call writes is read and zeroed back in that call by its reader (the
// tile's owner, or the group peer the result goes to). Parity double-buffering: a rank writes the
// region of call c + 2 only after its call c + 1 completed, which needed partials of call c + 1
// from the reader's rank, i.e. after the reader's call c (and its zero-backs) completed.
__device__ __forceinline__ size_t combine_offset(uint32_t parity, int tile, int sender) {
  return kCombine + parity * kCombineParity +
         (size_t(tile) * WORLD + sender) * kFc2Words * TCAP * 8;
}
__device__ __forceinline__ size_t result_offset(uint32_t parity, int tile) {
  return kResult + parity * kResultParity + size_t(tile) * kFc2Words * TCAP * 8;
}
__device__ __forceinline__ void store_record_sys(uint64_t *p, uint64_t w) {
  asm volatile("st.relaxed.sys.global.b64 [%0],%1;" ::"l"(p), "l"(w) : "memory");
}

// ----- FC2 epilogue (consumers): warp w drains TMEM lane quarter w % 4 (tokens 32 (w % 4) + lane),
// columns 24 (w / 4) .. + 23, rounds each column to BF16 once and pushes four columns per word to
// the reducing rank of the token's group (consecutive lanes store consecutive words) -----
__device__ void fc2_push(Args const &a, Layout const &l, uint8_t *smem, uint32_t tmem, int tid,
                         int tile, uint32_t generation) {
  int const warp = tid >> 5, q = warp & 3, half = warp >> 2, t = 32 * q + (tid & 31);
  wait_bar(smem_address(smem + kBarDone2), 0);
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  float v0[8], v1[8], v2[8];
  uint32_t const column = tmem + (uint32_t(q) << 21) + kFc2Acc + 24 * half;
  load_acc8(column, v0);
  load_acc8(column + 8, v1);
  load_acc8(column + 16, v2);
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
  // The warp's last tensor-memory access: producer warp 8 frees the tensor memory once every
  // consumer warp got here (named barrier 6), off the kernel's tail.
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  asm volatile("bar.arrive 6,%0;" ::"n"(kConsumers + 32) : "memory");
  if (t >= l.tokens)
    return;
  float const v[24] = {v0[0], v0[1], v0[2], v0[3], v0[4], v0[5], v0[6], v0[7],
                       v1[0], v1[1], v1[2], v1[3], v1[4], v1[5], v1[6], v1[7],
                       v2[0], v2[1], v2[2], v2[3], v2[4], v2[5], v2[6], v2[7]};
  int const g = t >= l.first(1) ? 1 : 0, i = t - l.first(g);
  uint64_t *const slot =
      reinterpret_cast<uint64_t *>(a.arena[GROUP_RANKS * g + tile % GROUP_RANKS] +
                                   combine_offset(generation & 1u, tile, a.rank)) +
      i;
#pragma unroll
  for (int m = 0; m < kFc2Words / 2; ++m) {
    uint64_t const lo = bf16x2_rn(v[4 * m + 1], v[4 * m]),
                   hi = bf16x2_rn(v[4 * m + 3], v[4 * m + 2]);
    store_record_sys(slot + size_t(kFc2Words / 2 * half + m) * TCAP,
                     ~canonical_bf16x4(lo | (hi << 32)));
  }
}

// ----- the tile's TP8 combine, every thread of the CTA (worker w of kThreads); no CTA barrier:
// every word is polled until it is nonzero. A task is eight columns (two words) of one group token.
// -----
__device__ void combine(Args const &a, Layout const &l, int worker, int tile, uint32_t generation) {
  uint8_t *const arena = own_arena(a);
  uint32_t const parity = generation & 1u;
  constexpr int kPairs = kFc2Words / 2;
  int const tasks = l.rows * kPairs;
  if (a.rank % GROUP_RANKS == tile % GROUP_RANKS) {
    // The tile's owner in this group: the eight senders in rank order, then the residual; the
    // result goes to the group's three other ranks.
#pragma unroll 1
    for (int task = worker; task < tasks; task += kThreads) {
      int const pair = task / l.rows, i = task % l.rows;
      size_t const column = size_t(kFc2Rows) * tile + 8 * pair;
      uint4 const res =
          *reinterpret_cast<uint4 const *>(a.attention_residual + size_t(i) * H + column);
      auto address = [&](int k) {
        return reinterpret_cast<uint64_t *>(arena + combine_offset(parity, tile, k >> 1)) +
               size_t(2 * pair + (k & 1)) * TCAP + i;
      };
      // Every pending word is re-read each round (no sentinel round followed by a re-read round
      // trip).
      uint64_t w[2 * WORLD];
#pragma unroll
      for (int k = 0; k < 2 * WORLD; ++k)
        w[k] = load_record_sys(address(k));
      settle_nonzero(w, [&](int k) { return load_record_sys(address(k)); }, 48);
      uint32_t const rw[4] = {res.x, res.y, res.z, res.w};
      uint32_t result[4]; // column pairs (2 p, 2 p + 1) as BF16x2
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        uint64_t total = 0;
#pragma unroll
        for (int s = 0; s < WORLD; ++s) {
          uint64_t const r = expand_pair(uint32_t(~w[2 * s + (p >> 1)] >> (32 * (p & 1))));
          asm("add.rn.f32x2 %0,%0,%1;" : "+l"(total) : "l"(r));
        }
        uint32_t const reduced =
            bf16x2_rn(__uint_as_float(uint32_t(total >> 32)), __uint_as_float(uint32_t(total)));
        uint64_t output = expand_pair(reduced);
        uint64_t const residual = expand_pair(rw[p]);
        asm("add.rn.f32x2 %0,%0,%1;" : "+l"(output) : "l"(residual));
        result[p] =
            bf16x2_rn(__uint_as_float(uint32_t(output >> 32)), __uint_as_float(uint32_t(output)));
      }
      uint64_t const words[2] = {
          canonical_bf16x4(uint64_t(result[0]) | (uint64_t(result[1]) << 32)),
          canonical_bf16x4(uint64_t(result[2]) | (uint64_t(result[3]) << 32))};
#pragma unroll
      for (int d = 1; d < GROUP_RANKS; ++d) {
        uint64_t *const slot = reinterpret_cast<uint64_t *>(
                                   a.arena[GROUP_RANKS * l.group + (a.rank + d) % GROUP_RANKS] +
                                   result_offset(parity, tile)) +
                               i;
        store_record_sys(slot + size_t(2 * pair) * TCAP, ~words[0]);
        store_record_sys(slot + size_t(2 * pair + 1) * TCAP, ~words[1]);
      }
      *reinterpret_cast<uint4 *>(a.out + size_t(i) * H + column) =
          make_uint4(uint32_t(words[0]), uint32_t(words[0] >> 32), uint32_t(words[1]),
                     uint32_t(words[1] >> 32));
    }
    // The zero-back of every word read above, once every thread of the CTA issued its result pushes
    // (the 384 threads of a tile CTA all run the combine): no result push waits behind another
    // thread's zero-backs in the SM's store path. The words' next writer is the call after the next
    // one (parity), after this call ended.
    asm volatile("bar.sync 4,%0;" ::"n"(kThreads) : "memory");
#pragma unroll 1
    for (int task = worker; task < tasks; task += kThreads) {
      int const pair = task / l.rows, i = task % l.rows;
#pragma unroll
      for (int k = 0; k < 2 * WORLD; ++k)
        store_record_sys(
            reinterpret_cast<uint64_t *>(arena + combine_offset(parity, tile, k >> 1)) +
                size_t(2 * pair + (k & 1)) * TCAP + i,
            0ull); // .sys: morally strong with the sender's next store of this word
    }
    return;
  }
  // Another rank of the group reduced the tile: copy its result columns.
#pragma unroll 1
  for (int task = worker; task < tasks; task += kThreads) {
    int const pair = task / l.rows, i = task % l.rows;
    auto address = [&](int k) {
      return reinterpret_cast<uint64_t *>(arena + result_offset(parity, tile)) +
             size_t(2 * pair + k) * TCAP + i;
    };
    uint64_t w[2] = {load_record_sys(address(0)), load_record_sys(address(1))};
    settle_nonzero(w, [&](int k) { return load_record_sys(address(k)); }, 48);
    uint64_t const w0 = ~w[0], w1 = ~w[1];
    *reinterpret_cast<uint4 *>(a.out + size_t(i) * H + size_t(kFc2Rows) * tile + 8 * pair) =
        make_uint4(uint32_t(w0), uint32_t(w0 >> 32), uint32_t(w1), uint32_t(w1 >> 32));
    store_record_sys(address(0),
                     0ull); // .sys: morally strong with the owner's next store of this word
    store_record_sys(address(1), 0ull);
  }
}

} // namespace

__global__ __launch_bounds__(kThreads,
                             1) void dense_mlp_kernel(const __grid_constant__ KernelArgs k) {
  extern __shared__ __align__(1024) uint8_t smem[];
  Args const &a = k.a;
  int const tid = int(threadIdx.x), unit = int(blockIdx.x) / kSplits,
            split = int(blockIdx.x) % kSplits;
  int const tile = int(blockIdx.x); // the FC2 tile of CTAs below kFc2Tiles
  bool const fc2 = tile < kFc2Tiles, owner = fc2 && a.rank % GROUP_RANKS == tile % GROUP_RANKS;
  Layout const l = layout_of(a);
  // Entry: everything that does not depend on the call's inputs starts before the CTA barrier, the
  // consumers pack and exchange the inputs meanwhile.
  uint32_t w[2][kFc2Panels]; // producers: the FC2 weight scales of tile rows lane and 32 + lane (12
                             // panels each)
  if (tid >= kConsumers) {
    int const ptid = tid - kConsumers, lane = ptid & 31;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      int const row = lane + 32 * r;
#pragma unroll
      for (int v = 0; v < kFc2Panels / 4; ++v) {
        uint4 const bits = fc2 && row < kFc2Rows
                               ? *reinterpret_cast<uint4 const *>(
                                     a.fc2_sf + size_t(kFc2Rows * tile + row) * (I / 32) + 16 * v)
                               : make_uint4(0, 0, 0, 0);
        w[r][4 * v] = bits.x;
        w[r][4 * v + 1] = bits.y;
        w[r][4 * v + 2] = bits.z;
        w[r][4 * v + 3] = bits.w;
      }
    }
    if (ptid >= 96) {
      if (ptid == 96) {
        init_bar(smem_address(smem + kBarAFull), 1); // the weight-scale copies
        for (int box = 0; box < kWeightBoxes; ++box)
          init_bar(smem_address(smem + kBarABox + 8 * box),
                   1); // the transfer of the box's four weight pages
        init_bar(smem_address(smem + kBarPublished), 1); // this CTA's intermediate publication
        init_bar(smem_address(smem + kBarSfFull), 1);    // the input-scale panels' transfer
        for (int slot = 0; slot < kMaxSlots; ++slot) {
          init_bar(smem_address(smem + kBarBFull + 8 * slot), 1);  // the input page
          init_bar(smem_address(smem + kBarBEmpty + 8 * slot), 1); // the MMAs that read it
        }
        init_bar(smem_address(smem + kBarDone1), 1);
        init_bar(smem_address(smem + kBarW2Full),
                 1 + 4); // the weight tile's transfer, four weight-scale warps
        for (int slot = 0; slot < kFc2Panels; ++slot) {
          init_bar(smem_address(smem + kBarMFull + 8 * slot),
                   1); // the intermediate panel and its scales
          init_bar(smem_address(smem + kBarMEmpty + 8 * slot), 1); // the MMAs that read it
        }
        init_bar(smem_address(smem + kBarDone2), 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        prefetch_map(&k.maps.map[Fc1Value]);
        prefetch_map(&k.maps.map[InputValue]);
        prefetch_map(&k.maps.map[Fc2Value]);
        prefetch_map(&k.maps.map[MidValue]);
        static_assert(kFc1Pages / kWeightBoxes == 4);
#pragma unroll 1
        for (int box = 0; box < kWeightBoxes / 2; ++box) {
          uint32_t const box_full = smem_address(smem + kBarABox + 8 * box);
          expect_bytes(box_full, 4 * kPageBytes);
          tma_load_5d(smem + kA + box * 4 * kPageBytes, &k.maps.map[Fc1Value], 0, 0, 0, unit,
                      kFc1Pages * split + 4 * box, box_full);
        }
        *reinterpret_cast<uint32_t *>(smem + kGenerationSlot) =
            load_relaxed_gpu(line(own_arena(a), kGenerations, int(blockIdx.x))) + 1u;
      }
      // The second half of the weight stream once every consumer warp's input rows returned (named
      // barrier 5).
      __syncwarp();
      asm volatile("bar.sync 5,%0;" ::"n"(kConsumers + 32) : "memory");
      if (ptid == 96) {
#pragma unroll 1
        for (int box = kWeightBoxes / 2; box < kWeightBoxes; ++box) {
          uint32_t const box_full = smem_address(smem + kBarABox + 8 * box);
          expect_bytes(box_full, 4 * kPageBytes);
          tma_load_5d(smem + kA + box * 4 * kPageBytes, &k.maps.map[Fc1Value], 0, 0, 0, unit,
                      kFc1Pages * split + 4 * box, box_full);
        }
      }
    } else if (ptid >= 32 && ptid < 64) {
      stage_fc1_weight_scales(a, smem, unit, split, lane);
    }
    if (ptid < 32) {
      // The tensor memory is allocated by producer warp 8, so no consumer warp starts its input
      // rows late.
      tmem_alloc(smem_address(smem + kTmemSlot), kTmemColumns);
      tmem_relinquish();
    }
  } else {
    pack_input(k, l, tid);
  }
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  uint32_t const generation = *reinterpret_cast<uint32_t const *>(smem + kGenerationSlot);
  uint32_t const tmem = *reinterpret_cast<uint32_t const *>(smem + kTmemSlot);
  // This CTA's generation line is read only at the start of a call (both reads precede the CTA
  // barrier above).
  if (tid == 0)
    *line(own_arena(a), kGenerations, int(blockIdx.x)) = generation;
  if (tid >= kConsumers) {
    int const ptid = tid - kConsumers;
    if (ptid == 64) {
      produce_fc1_inputs(k, l, smem, unit, split, generation);
    } else if (ptid >= 32 && ptid < 64) {
      copy_fc1_weight_scales(smem, tmem);
    } else if (ptid == 96 && fc2) {
      // The FC2 weight tile (and, as the tile's owner, the residual columns of every token of the
      // group) into L2 once this CTA's FC1 weights landed: these HBM reads stay off the
      // latency-critical input exchange and the FC1 weight stream, and still land long before the
      // intermediate publication.
      wait_bar(smem_address(smem + kBarABox) + 8 * (kWeightBoxes - 1), 0);
      tma_prefetch_3d(&k.maps.map[Fc2Value], 0, kFc2Rows * tile, 0);
      if (owner) {
#pragma unroll 1
        for (int i = 0; i < l.rows; ++i)
          prefetch_l2(a.attention_residual + size_t(i) * H + size_t(kFc2Rows) * tile, kFc2Rows * 2);
      }
    }
    if (fc2) {
      produce_fc2(k, l, smem, tmem, ptid, tile, generation, w);
      wait_bar(smem_address(smem + kBarDone2), 0); // the tile's partials are being pushed by now
      if (ptid < 32) {
        // Every consumer warp drained the FC2 accumulator (named barrier 6): the tensor memory is
        // free.
        __syncwarp();
        asm volatile("bar.sync 6,%0;" ::"n"(kConsumers + 32) : "memory");
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        tmem_free(tmem, kTmemColumns);
      }
      combine(a, l, tid, tile, generation);
    }
  } else {
    if (tid < 32 && elect_one())
      issue_fc1(l, smem, tmem);
    __syncwarp(); // the epilogue's TMEM loads are warp-collective
    fc1_epilogue(a, l, smem, tmem, tid, unit, split);
    if (fc2) {
      if (tid < 32 && elect_one())
        issue_fc2(l, smem, tmem);
      __syncwarp();
      fc2_push(a, l, smem, tmem, tid, tile, generation);
      combine(a, l, tid, tile, generation);
    }
  }
  if (!fc2) {
    // The FC1 epilogue's drain was the last tensor-memory access.
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    if (tid >= kConsumers && tid < kConsumers + 32)
      tmem_free(tmem, kTmemColumns);
  }
}

namespace {
CUresult encode(CUtensorMap *map, int rank, void const *pointer, uint64_t const *dims,
                uint64_t const *strides, uint32_t const *box) {
  uint32_t const step[5] = {1, 1, 1, 1, 1};
  return cuTensorMapEncodeTiled(
      map, CU_TENSOR_MAP_DATA_TYPE_UINT8, rank, const_cast<void *>(pointer), dims, strides, box,
      step, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}
} // namespace

cudaError_t encode_maps(Args const &a, Maps *maps) {
  CUresult status = CUDA_SUCCESS;
  auto check = [&](CUresult result) {
    if (status == CUDA_SUCCESS)
      status = result;
  };
  uint8_t const *arena = a.arena[a.rank];
  // The input and intermediate boxes carry the plan's padded call tokens (the kernel's MMA N).
  uint32_t const padded = uint32_t((Q * (a.requests[0] + a.requests[1]) + 15) / 16 * 16);
  {
    // FC1: per K128 page, a unit's 32 gate rows then its 32 up rows (8 KiB, SW128); a box holds
    // four pages.
    uint64_t dims[5] = {128, uint64_t(kChannels), 2, uint64_t(kUnits), uint64_t(H / 128)};
    uint64_t strides[4] = {uint64_t(H), uint64_t(H) * I, uint64_t(kChannels) * H, 128};
    uint32_t box[5] = {128, uint32_t(kChannels), 2, 1, 4};
    check(encode(&maps->map[Fc1Value], 5, a.fc1, dims, strides, box));
  }
  {
    // The call tokens' MXFP8 input: one K128 page of the padded call tokens per box.
    uint64_t dims[3] = {128, uint64_t(TCAP), uint64_t(H / 128)}, strides[2] = {uint64_t(H), 128};
    uint32_t box[3] = {128, padded, 1};
    check(encode(&maps->map[InputValue], 3, arena + kInput, dims, strides, box));
  }
  {
    // FC2: a tile's 48 rows of all twelve K128 panels (6 KiB each).
    uint64_t dims[3] = {128, uint64_t(H), uint64_t(I / 128)}, strides[2] = {uint64_t(I), 128};
    uint32_t box[3] = {128, uint32_t(kFc2Rows), uint32_t(kFc2Panels)};
    check(encode(&maps->map[Fc2Value], 3, a.fc2, dims, strides, box));
  }
  {
    // The intermediate: one K128 panel of the padded call tokens per box.
    uint64_t dims[3] = {128, uint64_t(TCAP), uint64_t(I / 128)}, strides[2] = {uint64_t(I), 128};
    uint32_t box[3] = {128, padded, 1};
    check(encode(&maps->map[MidValue], 3, arena + kMid, dims, strides, box));
  }
  return status == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue;
}

cudaError_t configure_kernel(int device, int *resident_ctas) {
  cudaError_t status = cudaFuncSetAttribute(
      dense_mlp_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes);
  if (status != cudaSuccess)
    return status;
  cudaDeviceProp properties{};
  if ((status = cudaGetDeviceProperties(&properties, device)) != cudaSuccess)
    return status;
  int per_sm = 0;
  status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, dense_mlp_kernel, kThreads,
                                                         kSmemBytes);
  if (status != cudaSuccess)
    return status;
  *resident_ctas = properties.cooperativeLaunch ? per_sm * properties.multiProcessorCount : 0;
  return cudaSuccess;
}

cudaError_t launch(KernelArgs const &arguments, cudaStream_t stream) {
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(kGrid);
  config.blockDim = dim3(kThreads);
  config.dynamicSmemBytes = kSmemBytes;
  config.stream = stream;
  cudaLaunchAttribute attribute{};
  attribute.id = cudaLaunchAttributeCooperative;
  attribute.val.cooperative = 1;
  config.attrs = &attribute;
  config.numAttrs = 1;
  return cudaLaunchKernelEx(&config, dense_mlp_kernel, arguments);
}
} // namespace DENSE_NS::kernels
