#include <cuda.h>
#include <cuda_runtime.h>

#include "include/sm100/common/device.cuh"
#include "src/mega_dense_mlp_kernel.hpp"

namespace DENSE_NS::kernels {
namespace {

// The call's layout: tokens of group g start at first(g); padded is the MMA N (a multiple of 16).
struct Layout {
  int n[GROUPS], tokens, padded, group, rows;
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
  return l;
}

constexpr uint32_t kFull = 0xffffffffu;

// FC2 weight panel p's shared-memory offset: panels 0..2 in the consumed staging, panel 3 on
// retired FC1 box 0.
__device__ __forceinline__ constexpr int fc2_panel(int p) {
  return p < kFc2EarlyPanels ? kStaging + p * kFc2PanelBytes : kA;
}

// FC1 box b's shared-memory offset (box 0 = pages 0..3, boxes 1, 2 = pages 4..5, 6..7) and page p's
// box.
__device__ __forceinline__ constexpr int fc1_box(int b) {
  return b == 0 ? kA : kA + kFc1BoxBytes + (b - 1) * kFc1TailBytes;
}
__device__ __forceinline__ constexpr int fc1_box_of(int page) {
  return page < kFc1BoxPages ? 0 : 1 + (page - kFc1BoxPages) / kFc1TailPages;
}
__device__ __forceinline__ constexpr int fc1_box_first(int b) {
  return b == 0 ? 0 : kFc1BoxPages + (b - 1) * kFc1TailPages;
}

// SW128 K-major operand rows of 128 bytes (1024-byte aligned base): the 16-byte chunk c of row r
// sits at c ^ (r & 7).
__device__ __forceinline__ int sw128(int row, int byte) {
  return row * 128 + ((((byte >> 4) ^ row) & 7) << 4) + (byte & 15);
}

// Arena records.
__device__ __forceinline__ size_t input_word(int parity, int token, int page) {
  return kInput + ((size_t(parity) * TCAP + token) * kPages + page) * 256;
}
// Scale words [parity][K split][token][8 pages of the split]: the 16 words a CTA sends (two tokens)
// fill one line.
__device__ __forceinline__ size_t input_scale(int parity, int token, int page) {
  return kInputScale + ((size_t(parity) * kFc1Splits + page / 8) * TCAP + token) * 64 +
         (page % 8) * 8;
}
__device__ __forceinline__ size_t mid_record(int copy, int token, int group) {
  return kMid + size_t(copy) * kMidCopyBytes + (size_t(token) * kGroups + group) * kMidRecord;
}
__device__ __forceinline__ size_t red1_word(int unit, int split, int token, int row) {
  return kRed1 + (((size_t(unit) * kFc1Splits + split) * TCAP + token) * 128 + row) * 8;
}
__device__ __forceinline__ size_t red2_word(int unit, int split, int token, int row) {
  return kRed2 + (((size_t(unit) * kFc2Splits + split) * TCAP + token) * 128 + row) * 8;
}
// Combine records: [parity][tile][sender][token of the group] 64 tagged words, word j = BF16 rows 2
// j, 2 j + 1.
__device__ __forceinline__ size_t combine_record(int parity, int unit, int sender, int i) {
  return kCombine +
         (((size_t(parity) * kFc2Units + unit) * WORLD + sender) * TCAP + i) * kCombineRecord;
}
__device__ __forceinline__ size_t result_record(int parity, int unit, int i) {
  return kResult + ((size_t(parity) * kFc2Units + unit) * TCAP + i) * kCombineRecord;
}

__device__ __forceinline__ uint4 load_nc(void const *p) {
  return __ldg(reinterpret_cast<uint4 const *>(p));
}
__device__ __forceinline__ uint2 load_nc2(void const *p) {
  return __ldg(reinterpret_cast<uint2 const *>(p));
}

// Four E4M3 codes (round to nearest even, satfinite), the first value in the lowest byte.
__device__ __forceinline__ uint32_t e4m3x4(float a, float b, float c, float d) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(b), "f"(a));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(d), "f"(c));
  return uint32_t(lo) | (uint32_t(hi) << 16);
}

// MXFP8 of a lane's 8 consecutive BF16 values; four aligned lanes hold one 32-value group (the
// group amax follows fmaxf semantics, NaN excluded; all-NaN groups take the NaN amax). Every lane
// of the warp must call it.
__device__ __forceinline__ uint8_t quantize8(uint4 raw, uint32_t &lo, uint32_t &hi) {
  uint32_t const w[4] = {raw.x, raw.y, raw.z, raw.w};
  float v[8];
  int ordered = -1;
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
  ordered = max(ordered, __shfl_xor_sync(kFull, ordered, 1));
  ordered = max(ordered, __shfl_xor_sync(kFull, ordered, 2));
  uint8_t const scale = m3::ue8m0_up(__int_as_float(ordered) * (1.f / 448.f));
  float const inverse = m3::input_inv_scale(scale);
  lo = e4m3x4(v[0] * inverse, v[1] * inverse, v[2] * inverse, v[3] * inverse);
  hi = e4m3x4(v[4] * inverse, v[5] * inverse, v[6] * inverse, v[7] * inverse);
  return scale;
}
// The four group scales of a 16-lane half (one K128 page): lanes 0, 4, 8, 12 of the half, K order.
__device__ __forceinline__ uint32_t page_scales(uint8_t scale, int lane) {
  int const base = lane & 16;
  uint32_t const s0 = __shfl_sync(kFull, uint32_t(scale), base);
  uint32_t const s1 = __shfl_sync(kFull, uint32_t(scale), base + 4);
  uint32_t const s2 = __shfl_sync(kFull, uint32_t(scale), base + 8);
  uint32_t const s3 = __shfl_sync(kFull, uint32_t(scale), base + 12);
  return s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
}

// ----- FC1 input: the CTA's 8 K128 pages (K split) of every call token, built in shared memory
// ----- A pair is (row, page) of one group: 128 values, 16 lanes x 8. Thread slot = tid / 16 (16
// pairs per round).
constexpr int kMaxRounds = 3 * Q / 2; // 24 rows of a group, two per round

// This group's share for the peer group: CTA unit u < rows / 2 sends round u (rows 2 u, 2 u + 1,
// the 8 pages of its K split), so a receiver waits on the first rows / 2 units of its split only.
// The share is loaded straight into registers and leaves, generation-tagged, before the CTA's
// set-up barrier.
__device__ __forceinline__ uint4 load_share(Args const &a, Layout const &l, int tid, int unit,
                                            int split) {
  int const slot = tid >> 4, sub = tid & 15;
  uint4 share = make_uint4(0, 0, 0, 0);
  if (2 * unit < l.rows)
    share = load_nc(a.post_attention_norm + size_t(2 * unit + (slot >> 3)) * H +
                    (8 * split + (slot & 7)) * 128 + 8 * sub);
  return share;
}
__device__ __forceinline__ void send_share(Args const &a, Layout const &l, uint4 share, int tid,
                                           int unit, int split, uint32_t generation) {
  int const lane = tid & 31, slot = tid >> 4, sub = tid & 15;
  if (2 * unit < l.rows) {
    uint8_t *const peer = a.arena[a.rank ^ GROUP_RANKS];
    int const parity = int(generation & 1u);
    uint32_t lo, hi;
    uint32_t const scales = page_scales(quantize8(share, lo, hi), lane);
    int const token = l.first(l.group) + 2 * unit + (slot >> 3), page = 8 * split + (slot & 7);
    put2_sys(peer + input_word(parity, token, page) + 16 * sub, tagged(lo, generation),
             tagged(hi, generation));
    if (sub == 0)
      put_sys(peer + input_scale(parity, token, page), tagged(scales, generation));
  }
}

// This group's BF16 rows of the K split into the staging through the LSU (the TMA engine keeps the
// weight stream): thread (slot, sub) copies the 16 bytes it quantizes in each round.
__device__ __forceinline__ void stage_rows(Args const &a, Layout const &l, uint8_t *smem, int tid,
                                           int split) {
  int const slot = tid >> 4, sub = tid & 15;
#pragma unroll 1
  for (int r = 0; 2 * r < l.rows; ++r) {
    int const row = 2 * r + (slot >> 3), page = slot & 7;
    asm volatile("cp.async.cg.shared.global [%0],[%1],16;" ::"r"(smem_address(
                     smem + kStaging + row * kStagingRowBytes + page * 256 + 16 * sub)),
                 "l"(a.post_attention_norm + size_t(row) * H + (H / kFc1Splits) * split +
                     page * 128 + 8 * sub)
                 : "memory");
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
}

// The peer group's kRounds rounds (two rows x 8 pages each) of the K split: a stale word is re-read
// in every pass, all of them per round trip; thread tid also takes the scale word of (row tid / 8,
// page tid % 8).
template <int kRounds>
__device__ __forceinline__ void poll_peer(uint8_t const *own, uint8_t *smem, int tid, int split,
                                          int parity, int peer_first, uint32_t generation) {
  int const slot = tid >> 4, sub = tid & 15;
  uint8_t const *const peer_word =
      own + input_word(parity, peer_first + (slot >> 3), 8 * split + (slot & 7)) + 16 * sub;
  constexpr size_t kRoundStride = size_t(2) * kPages * 256; // two tokens
  uint64_t word[kRounds][2] = {};
  bool const scaling = tid < 16 * kRounds;
  uint8_t const *const peer_scale =
      own + input_scale(parity, peer_first + (tid >> 3), 8 * split + (tid & 7));
  uint64_t scale_word = scaling ? 0ull : tagged(0, generation);
  for (;;) {
    bool pending = false;
#pragma unroll
    for (int r = 0; r < kRounds; ++r)
      if (!(current(word[r][0], generation) && current(word[r][1], generation))) {
        pending = true;
        get2_sys(peer_word + r * kRoundStride, word[r][0], word[r][1]);
      }
    if (!current(scale_word, generation)) {
      pending = true;
      scale_word = get_sys(peer_scale);
    }
    if (!pending)
      break;
  }
#pragma unroll
  for (int r = 0; r < kRounds; ++r) {
    int const token = peer_first + 2 * r + (slot >> 3), page = slot & 7;
    *reinterpret_cast<uint2 *>(smem + kB + page * kBPageBytes + sw128(token, 8 * sub)) =
        make_uint2(uint32_t(word[r][0]), uint32_t(word[r][1]));
  }
  if (scaling) {
    int const token = peer_first + (tid >> 3), page = tid & 7;
    *reinterpret_cast<uint4 *>(smem + kSfbPanels + page * 512 + token * 16) =
        make_uint4(uint32_t(scale_word), 0, 0, 0);
  }
}

__device__ void build_input(Args const &a, Layout const &l, uint8_t *smem, int tid, int split,
                            uint32_t generation) {
  int const lane = tid & 31, slot = tid >> 4, sub = tid & 15;
  int const parity = int(generation & 1u), g = l.group, peer_group = g ^ 1;
  uint8_t *const own = own_arena(a);
  // (1) This group's rows from the staged BF16 copy (each thread copied exactly the chunks it
  // quantizes), one round (two rows x 8 pages) per iteration.
  asm volatile("cp.async.wait_all;" ::: "memory");
#pragma unroll 1
  for (int r = 0; 2 * r < l.rows; ++r) {
    int const row = 2 * r + (slot >> 3), page = slot & 7;
    uint4 const raw = *reinterpret_cast<uint4 const *>(smem + kStaging + row * kStagingRowBytes +
                                                       page * 256 + 16 * sub);
    uint32_t lo, hi;
    uint32_t const scales = page_scales(quantize8(raw, lo, hi), lane);
    int const token = l.first(g) + row;
    *reinterpret_cast<uint2 *>(smem + kB + page * kBPageBytes + sw128(token, 8 * sub)) =
        make_uint2(lo, hi);
    if (sub == 0)
      *reinterpret_cast<uint4 *>(smem + kSfbPanels + page * 512 + token * 16) =
          make_uint4(scales, 0, 0, 0);
  }
  // The staging is consumed (one arrival per warp): FC2 weight panels 0..2 may land there before
  // the peer input does.
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncwarp();
  if (lane == 0)
    arrive_bar(smem_address(smem + kBarStaged));
  // (2) The peer group's words (written over NVLink into this rank's arena), polled right after the
  // own rows; the poll is specialized on the peer group's request count (n <= 3), so no pass checks
  // rounds past its rows.
  int const peer_n = peer_group ? l.n[1] : l.n[0], peer_first = l.first(peer_group);
  if (peer_n == 1)
    poll_peer<Q / 2>(own, smem, tid, split, parity, peer_first, generation);
  else if (peer_n == 2)
    poll_peer<Q>(own, smem, tid, split, parity, peer_first, generation);
  else
    poll_peer<kMaxRounds>(own, smem, tid, split, parity, peer_first, generation);
  // (3) Rows past the call tokens are zero.
  for (int k = tid; k < (TCAP - l.tokens) * kFc1Pages * 8; k += kConsumers) {
    int const token = l.tokens + k / (kFc1Pages * 8), page = (k / 8) % kFc1Pages, chunk = k % 8;
    *reinterpret_cast<uint4 *>(smem + kB + page * kBPageBytes + token * 128 + chunk * 16) =
        make_uint4(0, 0, 0, 0);
  }
  for (int k = tid; k < (TCAP - l.tokens) * kFc1Pages; k += kConsumers) {
    int const token = l.tokens + k / kFc1Pages, page = k % kFc1Pages;
    *reinterpret_cast<uint4 *>(smem + kSfbPanels + page * 512 + token * 16) =
        make_uint4(0, 0, 0, 0);
  }
  // The pages and scale panels are read by the tensor core (async proxy).
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  consumer_sync();
}

// ----- producers -----
// Warp 9: the unit's FC1 weight scales, the native 32x128b panel of each page (row r's four K32
// codes at (r & 31) * 16 + (r >> 5) * 4; MMA rows 0..63 the unit's gate rows, 64..127 its up rows),
// then TMEM.
__device__ void produce_fc1_weight_scales(uint8_t *smem, uint32_t tmem, int lane) {
  // The raw [128 MMA rows][32 bytes] scales of the unit's K split arrive by TMA ahead of the weight
  // stream.
  wait_bar(smem_address(smem + kBarSfaRaw), 0);
  uint4 raw[4][2];
#pragma unroll
  for (int chunk = 0; chunk < 4; ++chunk)
#pragma unroll
    for (int vec = 0; vec < 2; ++vec)
      raw[chunk][vec] =
          *reinterpret_cast<uint4 const *>(smem + kSfaRaw + (lane + 32 * chunk) * 32 + 16 * vec);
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
  if (elect_one()) {
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#pragma unroll
    for (int page = 0; page < kFc1Pages; ++page)
      copy_scales(tmem + kFc1Sfa + 4 * page, scale_desc(smem + kSfaStage + page * 512));
    tc_commit(smem_address(smem + kBarSfa));
  }
  __syncwarp();
}

// Producer warps 8..11: the tile's FC2 weight scales into their TMEM lane quarter (the native
// layout repeats in all four quarters): column 4 p + j holds row 32 j + lane's four K32 codes of
// panel p.
__device__ void produce_fc2_weight_scales(uint8_t *smem, uint32_t tmem, int ptid) {
  int const lane = ptid & 31;
  // The raw [128 rows][16 bytes] scales of the tile's K split arrive by TMA ahead of the weight
  // stream.
  wait_bar(smem_address(smem + kBarSfa2Raw), 0);
  uint4 w[4];
#pragma unroll
  for (int j = 0; j < 4; ++j)
    w[j] = *reinterpret_cast<uint4 const *>(smem + kSfa2Raw + (lane + 32 * j) * 16);
  uint32_t const sfa = tmem + (uint32_t(ptid / 32) << 21) + kFc2Sfa;
  store_tmem8(sfa, w[0].x, w[1].x, w[2].x, w[3].x, w[0].y, w[1].y, w[2].y, w[3].y);
  store_tmem8(sfa + 8, w[0].z, w[1].z, w[2].z, w[3].z, w[0].w, w[1].w, w[2].w, w[3].w);
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncwarp();
  if (lane == 0)
    arrive_bar(smem_address(smem + kBarFc2Sfa));
}

// ----- FC1 MMA: one issuer, one FP32 accumulator chain in K order -----
__device__ void issue_fc1(uint8_t *smem, uint32_t tmem, int n) {
  wait_bar(smem_address(smem + kBarSfa), 0);
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#pragma unroll
  for (int page = 0; page < kFc1Pages; ++page)
    copy_scales(tmem + kFc1Sfb + 4 * page, scale_desc(smem + kSfbPanels + page * 512));
  // Fully unrolled: constant descriptor offsets, so the issue after the input lands is a tight run
  // of MMAs per box.
#pragma unroll
  for (int page = 0; page < kFc1Pages; ++page) {
    int const box = fc1_box_of(page), inner = page - fc1_box_first(box);
    if (inner == 0) {
      wait_bar(smem_address(smem + kBarA + 8 * box), 0);
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    }
    uint64_t const ad = value_desc_strided(smem + fc1_box(box) + inner * 1024,
                                           (box == 0 ? kFc1BoxPages : kFc1TailPages) * 1024);
    uint64_t const bd = value_desc(smem + kB + page * kBPageBytes);
    uint32_t const sfa = tmem + kFc1Sfa + 4 * page, sfb = tmem + kFc1Sfb + 4 * page;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      uint32_t const word = uint32_t(kk) << 30;
      mma_mxf8(tmem + kFc1Acc, ad + uint64_t(2 * kk), bd + uint64_t(2 * kk), sfa | word, sfb | word,
               page != 0 || kk != 0, uint32_t(kk), n);
    }
    if (page == kFc1BoxPages - 1)
      tc_commit(smem_address(smem + kBarRetired)); // box 0 may take FC2 weight panel 3
  }
  tc_commit(smem_address(smem + kBarDone1));
}

// ----- FC1 epilogue: every split publishes all its token partials as tagged words; token t's owner
// (split t % 6) reads the six back in split order, sums them, activates and quantizes its two
// intermediate groups -----
__device__ void fc1_epilogue(Args const &a, Layout const &l, uint8_t *smem, uint32_t tmem, int tid,
                             int unit, int split, uint32_t generation) {
  int const warp = tid >> 5, lane = tid & 31, q = warp & 3, h = warp >> 2, row = 32 * q + lane;
  uint8_t *const arena = own_arena(a);
  wait_bar(smem_address(smem + kBarDone1), 0);
  __syncwarp();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  float v[16];
  load_acc16(tmem + (uint32_t(q) << 21) + kFc1Acc + 16 * h, v);
  // Token 16 h + i is owned by this split iff i % 6 == i1: the other splits' tokens are published,
  // the owned ones go to shared memory ([t / 6][row]) for this CTA's owner warps (no L2 round trip
  // when this split is the last to finish).
  int const i1 = ((split - (16 * h) % kFc1Splits) % kFc1Splits + kFc1Splits) % kFc1Splits;
  int const live = l.tokens - 16 * h;
  uint8_t *const mine = arena + red1_word(unit, split, 16 * h, row);
#pragma unroll
  for (int i = 0; i < 16; ++i)
    if (i < live && i % kFc1Splits != i1)
      put_gpu(mine + size_t(i) * 128 * 8, tagged(__float_as_uint(v[i]), generation));
  // The owned partials overwrite FC1 box 1, which TMA wrote and the FC1 MMAs read. Observing box
  // 1's barrier (its phase completed before the MMAs that Done1 tracks, so the wait returns at
  // once) orders the TMA write before the generic stores below, and the proxy fence orders the
  // async-proxy accesses to box 1 before them.
  wait_bar(smem_address(smem + kBarA + 8 * 1), 0);
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  float *const own_rows = reinterpret_cast<float *>(smem + kRed1Own);
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    float value = v[6 * k];
#pragma unroll
    for (int d = 1; d < kFc1Splits; ++d)
      value = select(i1 == d, 6 * k + d < 16 ? v[6 * k + d] : 0.f, value);
    if (i1 + 6 * k < 16 && i1 + 6 * k < live)
      own_rows[((16 * h + i1 + 6 * k) / kFc1Splits) * 128 + row] = value;
  }
  consumer_sync();
  // Warp w owns token t = split + 6 w; lane j: gate channels 2 j, 2 j + 1 (rows 2 j, 2 j + 1) and
  // the matching up channels (rows 64 + 2 j, 65 + 2 j), one 16-byte piece each per other split (its
  // own from shared memory). Lanes 0..15 hold the unit's first 32-channel group, lanes 16..31 its
  // second. Padded tokens (past the call's) get zero records: every record is rewritten every call.
  int const t = split + kFc1Splits * warp;
  uint32_t const tag = byte_tag(generation);
  if (warp >= 6 || t >= TCAP)
    return;
  bool const real = t < l.tokens;
  uint32_t pair = 0, scale = 0;
  if (real) {
    constexpr size_t kSplitStride = size_t(TCAP) * 128 * 8;
    uint8_t const *const base = arena + red1_word(unit, 0, t, 2 * lane);
    uint64_t word[kFc1Splits][2][2] = {};
    float2 const own_gate = *reinterpret_cast<float2 const *>(own_rows + warp * 128 + 2 * lane);
    float2 const own_up = *reinterpret_cast<float2 const *>(own_rows + warp * 128 + 64 + 2 * lane);
#pragma unroll
    for (int s = 0; s < kFc1Splits; ++s)
      if (s == split) {
        word[s][0][0] = tagged(__float_as_uint(own_gate.x), generation);
        word[s][0][1] = tagged(__float_as_uint(own_gate.y), generation);
        word[s][1][0] = tagged(__float_as_uint(own_up.x), generation);
        word[s][1][1] = tagged(__float_as_uint(own_up.y), generation);
      }
    for (;;) {
      bool pending = false;
#pragma unroll
      for (int s = 0; s < kFc1Splits; ++s)
#pragma unroll
        for (int k = 0; k < 2; ++k)
          if (!(current(word[s][k][0], generation) && current(word[s][k][1], generation))) {
            pending = true;
            get2_gpu(base + s * kSplitStride + k * 64 * 8, word[s][k][0], word[s][k][1]);
          }
      if (!pending)
        break;
    }
    float sum[2][2];
#pragma unroll
    for (int k = 0; k < 2; ++k)
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        float value[kFc1Splits];
#pragma unroll
        for (int s = 0; s < kFc1Splits; ++s)
          value[s] = __uint_as_float(uint32_t(word[s][k][c]));
        sum[k][c] = ((((value[0] + value[1]) + value[2]) + value[3]) + value[4]) + value[5];
      }
    // MXFP8 of the activated channels: the group amax over the half-warp's 32 values (fmaxf
    // semantics, NaN excluded; an all-NaN group takes the NaN amax).
    float const act0 = activation(sum[0][0], sum[1][0]), act1 = activation(sum[0][1], sum[1][1]);
    int const m0 = __float_as_int(fabsf(act0)), m1 = __float_as_int(fabsf(act1));
    int const mine = max(m0 > 0x7f800000 ? -1 : m0, m1 > 0x7f800000 ? -1 : m1);
    // The two halves' maxima as two independent warp reductions (each half contributes -1 to the
    // other's).
    int const lower = __reduce_max_sync(kFull, lane < 16 ? mine : -1);
    int const upper = __reduce_max_sync(kFull, lane < 16 ? -1 : mine);
    int const ordered = lane < 16 ? lower : upper;
    uint8_t const code_scale = m3::ue8m0_up(__int_as_float(ordered) * (1.f / 448.f));
    float const inverse = m3::input_inv_scale(code_scale);
    pair = uint32_t(m3::to_e4m3(act0 * inverse)) | (uint32_t(m3::to_e4m3(act1 * inverse)) << 8);
    scale = code_scale;
  }
  // Even lane 2 i of each half writes word i of its group's record: codes 4 i .. 4 i + 3 (its pair
  // and the next lane's), the group scale and the 8-bit call tag; the warp's two records fill their
  // whole 128-byte line.
  int const half = lane >> 4, w = lane & 15;
  uint32_t const next = __shfl_down_sync(kFull, pair, 1);
  uint64_t const record =
      uint64_t(pair | (next << 16)) | (uint64_t(scale) << 32) | (uint64_t(tag) << 56);
  if ((w & 1) == 0) {
#pragma unroll
    for (int copy = 0; copy < kMidCopies; ++copy)
      put_gpu(arena + mid_record(copy, t, 2 * unit + half) + 4 * w, record);
  }
}

// ----- FC2 input: the K split's 16 intermediate groups of every token slot (padded ones are zero
// records), built in shared memory, with the four panels' scale blocks ([token][16 bytes], the
// panel's four K32 codes in word 0) for tcgen05.cp -----
__device__ void fc2_input(Args const &a, Layout const &l, uint8_t *smem, int tid, int unit,
                          int split, uint32_t generation) {
  // The panels below overwrite FC1 input pages 0..3, which the FC1 MMAs read through the async
  // proxy. Every calling thread observed their completion itself (its wait on kBarDone1); the proxy
  // fence orders those reads before the generic stores.
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  uint8_t const *const arena = own_arena(a);
  uint32_t const tag = byte_tag(generation);
  // Warp w gathers panel p = w / 2 (groups 4 p .. 4 p + 3 of the split) for tokens 16 (w % 2) ..
  // + 15. Record task j of lane L: group 4 p + L % 4 of token t0 + 8 j (t0 = 16 (w % 2) + L / 4):
  // its 64-byte record as two 256-bit loads.
  int const warp = tid >> 5, lane = tid & 31, panel = warp >> 1;
  int const g = 4 * panel + (lane & 3), t0 = 16 * (warp & 1) + (lane >> 2);
  constexpr size_t kTaskStride = size_t(8) * kGroups * kMidRecord;
  uint8_t const *const base = arena + mid_record(unit % kMidCopies, t0, kFc2Groups * split + g);
  uint64_t quad[2][2][4] = {};
  for (;;) {
    bool pending = false;
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int k = 0; k < 2; ++k)
        if (!(current7(quad[j][k][0], tag) && current7(quad[j][k][1], tag) &&
              current7(quad[j][k][2], tag) && current7(quad[j][k][3], tag))) {
          pending = true;
          get4_gpu(base + j * kTaskStride + 32 * k, quad[j][k]);
        }
    if (!pending)
      break;
  }
  // Word i of a record holds codes 4 i .. 4 i + 3 in its low half and the group scale in byte 4.
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    int const t = t0 + 8 * j;
    uint8_t *const row = smem + kFc2B + (g >> 2) * kFc2BPanelBytes;
    *reinterpret_cast<uint4 *>(row + sw128(t, (g & 3) * 32)) =
        make_uint4(uint32_t(quad[j][0][0]), uint32_t(quad[j][0][1]), uint32_t(quad[j][0][2]),
                   uint32_t(quad[j][0][3]));
    *reinterpret_cast<uint4 *>(row + sw128(t, (g & 3) * 32 + 16)) =
        make_uint4(uint32_t(quad[j][1][0]), uint32_t(quad[j][1][1]), uint32_t(quad[j][1][2]),
                   uint32_t(quad[j][1][3]));
    smem[kSc2 + (g >> 2) * 512 + t * 16 + (g & 3)] = uint8_t(quad[j][0][0] >> 32);
  }
  // The panel and its scale block are read by the tensor core (async proxy): the issuer starts on a
  // panel as soon as its two warps are done.
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncwarp();
  if (lane == 0)
    arrive_bar(smem_address(smem + kBarPanel + 8 * panel));
}

__device__ void issue_fc2(uint8_t *smem, uint32_t tmem, int n) {
  wait_bar(smem_address(smem + kBarFc2Sfa), 0);
  uint64_t const bd = value_desc(smem + kFc2B);
#pragma unroll
  for (int p = 0; p < kFc2Panels; ++p) {
    // Panel p's intermediate and scale block (its two gathering warps), and its weights (their own
    // box): the MMAs of the first panels run while the later ones still stream in.
    wait_bar(smem_address(smem + kBarPanel + 8 * p), 0);
    wait_bar(smem_address(smem + kBarFc2W + 8 * p), 0);
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    // Column 4 p holds token lane's four K32 codes of panel p (tokens 32.. would sit in columns 4 p
    // + 1..3).
    copy_scales(tmem + kFc2Sfb + 4 * p, scale_desc(smem + kSc2 + p * 512));
    uint64_t const ad = value_desc(smem + fc2_panel(p));
#pragma unroll
    for (int kk = 0; kk < 4; ++kk)
      mma_mxf8(tmem + kFc2Acc, ad + uint64_t(2 * kk),
               bd + uint64_t(p * (kFc2BPanelBytes / 16) + 2 * kk), tmem + kFc2Sfa + 4 * p,
               tmem + kFc2Sfb + 4 * p, p != 0 || kk != 0, uint32_t(kk), n);
  }
  tc_commit(smem_address(smem + kBarDone2));
}

// ----- FC2 epilogue and the TP8 combine: every split publishes all its token partials; token t's
// owner (split t % 3) sums the three in split order, rounds once to BF16 and pushes the tile's rows
// of t to the tile's owner rank of t's group, which reduces the eight senders in rank order, adds
// the residual and sends the result to the group's other three ranks -----
__device__ void fc2_epilogue(Args const &a, Layout const &l, uint8_t *smem, uint32_t tmem, int tid,
                             int unit, int split, uint32_t generation) {
  int const warp = tid >> 5, lane = tid & 31, q = warp & 3, h = warp >> 2, row = 32 * q + lane;
  int const parity = int(generation & 1u);
  uint8_t *const arena = own_arena(a);
  // This group's tokens owned by this split (warp w finishes the w-th): their residual rows load
  // now.
  int const f0 = l.first(l.group);
  int const start = f0 + ((split - f0 % kFc2Splits) % kFc2Splits + kFc2Splits) % kFc2Splits;
  int const own_tokens =
      start < f0 + l.rows ? (f0 + l.rows - start + kFc2Splits - 1) / kFc2Splits : 0;
  bool const receiving = warp < own_tokens;
  int const own_i = start + kFc2Splits * warp - f0;
  size_t const column = size_t(kTileRows) * unit + 4 * lane;
  uint2 residual = make_uint2(0, 0);
  if (receiving)
    residual = load_nc2(a.attention_residual + size_t(own_i) * H + column);
  uint2 *output = reinterpret_cast<uint2 *>(a.out + size_t(own_i) * H + column);
  wait_bar(smem_address(smem + kBarDone2), 0);
  __syncwarp();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  float v[16];
  load_acc16(tmem + (uint32_t(q) << 21) + kFc2Acc + 16 * h, v);
  // The CTA's last tensor-memory access: the producer warps (waiting on this barrier) release TMEM
  // and thread 0 writes the call's generation line now, so the CTA's exit is not behind them.
  __syncwarp();
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  release_arrive();
  if (tid == 0) // the whole 32-byte line in one store
    asm volatile(
        "st.global.v4.b64 [%0],{%1,%2,%2,%2};" ::"l"(line(arena, kGenerations, int(blockIdx.x))),
        "l"(uint64_t(generation)), "l"(0ull)
        : "memory");
  // This half's tokens owned by this split: 16 h + i0 + 3 k (k < 6); the others are published
  // (token 16 h + i is owned iff i % 3 == i0).
  int const i0 = ((split - (16 * h) % kFc2Splits) % kFc2Splits + kFc2Splits) % kFc2Splits;
  int const live = l.tokens - 16 * h;
  uint8_t *const mine = arena + red2_word(unit, split, 16 * h, row);
#pragma unroll
  for (int i = 0; i < 16; ++i)
    if (i < live && i % kFc2Splits != i0)
      put_gpu(mine + size_t(i) * 128 * 8, tagged(__float_as_uint(v[i]), generation));
  // For the reduction, lane L takes the warp's rows 2 p, 2 p + 1 (p = L % 16) of the owned tokens k
  // = L / 16 + 2 m (m < 3): its own split's two values come from lanes 2 p and 2 p + 1, the other
  // two splits' as one 16-byte piece each.
  float own[6];
#pragma unroll
  for (int k = 0; k < 6; ++k)
    own[k] = select(
        i0 == 0, v[3 * k],
        select(i0 == 1, 3 * k + 1 < 16 ? v[3 * k + 1] : 0.f, 3 * k + 2 < 16 ? v[3 * k + 2] : 0.f));
  int const p = lane & 15, half = lane >> 4, pair_row = 32 * q + 2 * p;
  constexpr size_t kSplitStride = size_t(TCAP) * 128 * 8;
  int const other0 = split == 0 ? 1 : 0, other1 = split == 2 ? 1 : 2;
  uint8_t const *const base = arena + red2_word(unit, 0, 16 * h + i0, pair_row);
  uint64_t word[3][2][2];
#pragma unroll
  for (int m = 0; m < 3; ++m) {
    int const k = half + 2 * m;
    bool const valid = i0 + 3 * k < 16 && 16 * h + i0 + 3 * k < l.tokens;
#pragma unroll
    for (int o = 0; o < 2; ++o) {
      // The first poll pass leaves before the own-value shuffles below (they overlap its L2 round
      // trip).
      if (valid)
        get2_gpu(base + (o ? other1 : other0) * kSplitStride + size_t(3 * k) * 128 * 8,
                 word[m][o][0], word[m][o][1]);
      else
        word[m][o][0] = word[m][o][1] = tagged(0, generation);
    }
  }
  float self[3][2];
#pragma unroll
  for (int m = 0; m < 3; ++m)
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      float const even = __shfl_sync(kFull, own[2 * m], 2 * p + r),
                  odd = __shfl_sync(kFull, own[2 * m + 1], 2 * p + r);
      self[m][r] = half ? odd : even;
    }
  // The owned tokens' BF16 partial rows (one word = rows 2 p, 2 p + 1) go straight to the tile's
  // owner rank of the token's group (record of token i of the group at i * kCombineRecord); the
  // targets are ready before the poll.
  int const split_token = l.first(1);
  uint8_t *to0 =
      a.arena[unit % GROUP_RANKS] + combine_record(parity, unit, a.rank, 0) + 4 * pair_row;
  uint8_t *to1 = a.arena[GROUP_RANKS + unit % GROUP_RANKS] +
                 combine_record(parity, unit, a.rank, 0) + 4 * pair_row -
                 size_t(split_token) * kCombineRecord;
  pin(to0);
  pin(to1);
  for (;;) {
    bool pending = false;
#pragma unroll
    for (int m = 0; m < 3; ++m)
#pragma unroll
      for (int o = 0; o < 2; ++o)
        if (!(current(word[m][o][0], generation) && current(word[m][o][1], generation))) {
          pending = true;
          get2_gpu(base + (o ? other1 : other0) * kSplitStride +
                       size_t(3 * (half + 2 * m)) * 128 * 8,
                   word[m][o][0], word[m][o][1]);
        }
    if (!pending)
      break;
  }
#pragma unroll
  for (int m = 0; m < 3; ++m) {
    int const k = half + 2 * m, t = 16 * h + i0 + 3 * k;
    if (i0 + 3 * k < 16 && t < l.tokens) {
      float sum[2];
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        float const w0 = __uint_as_float(uint32_t(word[m][0][r])),
                    w1 = __uint_as_float(uint32_t(word[m][1][r]));
        float const x0 = split == 0 ? self[m][r] : w0;
        float const x1 = split == 0 ? w0 : split == 1 ? self[m][r] : w1;
        float const x2 = split == 2 ? self[m][r] : w1;
        sum[r] = (x0 + x1) + x2;
      }
      put_sys((t >= split_token ? to1 : to0) + size_t(t) * kCombineRecord,
              tagged(bf16x2_rn(sum[1], sum[0]), generation));
    }
  }
  if (!receiving)
    return;
  // Warp w finishes this group's w-th token owned by this split, rows 4 lane..4 lane + 3.
  bool const owner = a.rank % GROUP_RANKS == unit % GROUP_RANKS;
  pin(output);
  uint2 result;
  if (owner) {
    // The eight senders in rank order, then the residual; the result goes to the group's other
    // three ranks (their records are addressed before the poll).
    uint8_t *peer[GROUP_RANKS - 1];
#pragma unroll
    for (int d = 1; d < GROUP_RANKS; ++d) {
      peer[d - 1] = a.arena[GROUP_RANKS * l.group + (a.rank + d) % GROUP_RANKS] +
                    result_record(parity, unit, own_i) + 16 * lane;
      pin(peer[d - 1]);
    }
    constexpr size_t kSenderStride = size_t(TCAP) * kCombineRecord;
    uint8_t const *const record = arena + combine_record(parity, unit, 0, own_i) + 16 * lane;
    uint64_t piece[WORLD][2] = {};
    for (;;) {
      bool pending = false;
#pragma unroll
      for (int s = 0; s < WORLD; ++s)
        if (!(current(piece[s][0], generation) && current(piece[s][1], generation))) {
          pending = true;
          get2_sys(record + s * kSenderStride, piece[s][0], piece[s][1]);
        }
      if (!pending)
        break;
    }
    uint32_t lo[WORLD], hi[WORLD];
#pragma unroll
    for (int s = 0; s < WORLD; ++s) {
      lo[s] = uint32_t(piece[s][0]);
      hi[s] = uint32_t(piece[s][1]);
    }
    result.x = reduce_pair(lo, m3::bf16(uint16_t(residual.x & 0xffffu)),
                           m3::bf16(uint16_t(residual.x >> 16)));
    result.y = reduce_pair(hi, m3::bf16(uint16_t(residual.y & 0xffffu)),
                           m3::bf16(uint16_t(residual.y >> 16)));
#pragma unroll
    for (int d = 1; d < GROUP_RANKS; ++d)
      put2_sys(peer[d - 1], tagged(result.x, generation), tagged(result.y, generation));
  } else {
    uint64_t x, y;
    get2_sys(arena + result_record(parity, unit, own_i) + 16 * lane, x, y);
    settle2_sys(arena + result_record(parity, unit, own_i) + 16 * lane, x, y, generation);
    result = make_uint2(uint32_t(x), uint32_t(y));
  }
  *output = result;
}

} // namespace

__global__ __launch_bounds__(kThreads,
                             1) void dense_mlp_kernel(const __grid_constant__ KernelArgs k) {
  extern __shared__ __align__(1024) uint8_t smem[];
  Args const &a = k.a;
  int const tid = int(threadIdx.x), block = int(blockIdx.x);
  int const unit1 = block / kFc1Splits, split1 = block % kFc1Splits;
  int const unit2 = block / kFc2Splits, split2 = block % kFc2Splits;
  Layout const l = layout_of(a);
  // The weight stream does not depend on the call's inputs: thread 352 sets it up first (maps,
  // barriers, the small weight-scale boxes), and requests the FC1 weight boxes once every consumer
  // warp has issued its loads of this group's rows (the share, the staging), so those rows do not
  // queue behind 18.9 MB of weights.
  if (tid == kConsumers + 96) {
    prefetch_map(&k.maps.map[Fc1Value]);
    prefetch_map(&k.maps.map[Fc1Tail]);
    prefetch_map(&k.maps.map[Fc2Value]);
    prefetch_map(&k.maps.map[Fc1Scale]);
    prefetch_map(&k.maps.map[Fc2Scale]);
#pragma unroll
    for (int box = 0; box < kFc1Boxes; ++box)
      init_bar(smem_address(smem + kBarA + 8 * box), 1);
    init_bar(smem_address(smem + kBarSfaRaw), 1);
    init_bar(smem_address(smem + kBarSfa2Raw), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    // The weight scales lead the stream: the FC1 MMAs need them as soon as the input and the
    // weights are in.
    expect_bytes(smem_address(smem + kBarSfaRaw), kSfaRawBytes);
    tma_load_3d(smem + kSfaRaw, &k.maps.map[Fc1Scale], (kFc1Pages * 4) * split1,
                kFc1Channels * unit1, 0, smem_address(smem + kBarSfaRaw));
    expect_bytes(smem_address(smem + kBarSfa2Raw), kSfa2RawBytes);
    tma_load_2d(smem + kSfa2Raw, &k.maps.map[Fc2Scale], kFc2Groups * split2, kTileRows * unit2,
                smem_address(smem + kBarSfa2Raw));
  }
  // The share rows and the call generation (both gate the peer-group send) are requested ahead of
  // the staging burst; the generation is first used after the burst is issued, so no thread waits
  // for it before the staging.
  uint4 share = make_uint4(0, 0, 0, 0);
  if (tid < kConsumers)
    share = load_share(a, l, tid, unit1, split1);
  uint32_t const previous = load_relaxed_gpu(line(own_arena(a), kGenerations, block));
  if (tid < kConsumers) {
    stage_rows(a, l, smem, tid, split1);
    rows_issued_arrive();
  } else if (tid >= kConsumers + 96) {
    __syncwarp();
    rows_issued_sync();
    if (tid == kConsumers + 96) {
#pragma unroll
      for (int box = 0; box < kFc1Boxes; ++box) {
        uint32_t const full = smem_address(smem + kBarA + 8 * box);
        expect_bytes(full, box == 0 ? kFc1BoxBytes : kFc1TailBytes);
        tma_load_5d(smem + fc1_box(box), &k.maps.map[box == 0 ? Fc1Value : Fc1Tail], 0, 0,
                    kFc1Pages * split1 + fc1_box_first(box), 8 * unit1, 0, full);
      }
    }
    __syncwarp();
  }
  uint32_t const generation = next_generation(previous);
  if (tid >= kConsumers && tid < kConsumers + 32) {
    tmem_alloc(smem_address(smem + kTmemSlot), kTmemColumns);
    tmem_relinquish();
  }
  if (tid < kConsumers)
    send_share(a, l, share, tid, unit1, split1, generation);
  if (tid == 0) {
    init_bar(smem_address(smem + kBarSfa), 1);
    init_bar(smem_address(smem + kBarRetired), 1);
    init_bar(smem_address(smem + kBarDone1), 1);
#pragma unroll
    for (int p = 0; p < kFc2Panels; ++p)
      init_bar(smem_address(smem + kBarFc2W + 8 * p), 1);
    init_bar(smem_address(smem + kBarFc2Sfa), 4);
#pragma unroll
    for (int p = 0; p < kFc2Panels; ++p)
      init_bar(smem_address(smem + kBarPanel + 8 * p), kConsumers / 32 / kFc2Panels);
    init_bar(smem_address(smem + kBarDone2), 1);
    init_bar(smem_address(smem + kBarStaged), kConsumers / 32);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncwarp();
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  uint32_t const tmem = *reinterpret_cast<uint32_t const *>(smem + kTmemSlot);
  if (tid >= kConsumers) {
    int const ptid = tid - kConsumers;
    if (ptid >= 32 && ptid < 64)
      produce_fc1_weight_scales(smem, tmem, ptid & 31);
    produce_fc2_weight_scales(smem, tmem, ptid);
    if (ptid == 96) {
      // FC2 weight panels 0..2 follow the FC1 weight stream into the staging once three quarters of
      // it landed (FC1 box 1) and the own rows there are quantized: the HBM queue stays full across
      // the FC1/FC2 boundary. Panel 3 takes FC1 box 0 once its MMAs retired. Suspending waits (no
      // spin competing with consumer warps 3 and 7 for issue slots); the staging is consumed long
      // before FC1 box 0 can retire (the input poll follows the own-row quantization).
      wait_bar(smem_address(smem + kBarA + 8 * 1), 0);
      wait_bar(smem_address(smem + kBarStaged), 0);
#pragma unroll
      for (int p = 0; p < kFc2EarlyPanels; ++p) {
        uint32_t const landed = smem_address(smem + kBarFc2W + 8 * p);
        expect_bytes(landed, kFc2PanelBytes);
        tma_load_4d_ef(smem + fc2_panel(p), &k.maps.map[Fc2Value], 0, 0, kFc2Panels * split2 + p,
                       16 * unit2, landed);
      }
      wait_bar(smem_address(smem + kBarRetired), 0);
      uint32_t const landed = smem_address(smem + kBarFc2W + 8 * (kFc2Panels - 1));
      expect_bytes(landed, kFc2PanelBytes);
      tma_load_4d_ef(smem + fc2_panel(kFc2Panels - 1), &k.maps.map[Fc2Value], 0, 0,
                     kFc2Panels * split2 + kFc2Panels - 1, 16 * unit2, landed);
    }
    // Once the consumers have read the FC2 accumulator (their matching barrier), warp 8 releases
    // tensor memory.
    __syncwarp();
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    release_sync();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    if (tid < kConsumers + 32)
      tmem_free(tmem, kTmemColumns);
  } else {
    build_input(a, l, smem, tid, split1, generation);
    if (tid < 32) {
      if (elect_one())
        issue_fc1(smem, tmem, l.padded);
      __syncwarp();
    }
    fc1_epilogue(a, l, smem, tmem, tid, unit1, split1, generation);
    // The intermediate cannot arrive before this CTA's own split reduction is done: no stale
    // polling passes until then.
    consumer_sync();
    fc2_input(a, l, smem, tid, unit2, split2, generation);
    if (tid < 32) {
      if (elect_one())
        issue_fc2(smem, tmem, l.padded);
      __syncwarp();
    }
    fc2_epilogue(a, l, smem, tmem, tid, unit2, split2, generation);
  }
}

namespace {
CUresult encode(CUtensorMap *map, int rank, void const *pointer, uint64_t const *dims,
                uint64_t const *strides, uint32_t const *box,
                CUtensorMapSwizzle swizzle = CU_TENSOR_MAP_SWIZZLE_128B) {
  uint32_t const step[5] = {1, 1, 1, 1, 1};
  return cuTensorMapEncodeTiled(
      map, CU_TENSOR_MAP_DATA_TYPE_UINT8, rank, const_cast<void *>(pointer), dims, strides, box,
      step, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}
} // namespace

cudaError_t encode_maps(Args const &a, Maps *maps) {
  CUresult status = CUDA_SUCCESS;
  auto check = [&](CUresult result) {
    if (status == CUDA_SUCCESS)
      status = result;
  };
  {
    // FC1 box: [gate/up 2][row group 8 of the unit][4 K128 pages][8 rows][128 bytes] (64 KiB,
    // SW128); dims run bytes, rows of a group, pages, row groups, gate/up.
    uint64_t dims[5] = {128, 8, uint64_t(H / 128), uint64_t(I / 8), 2};
    uint64_t strides[4] = {uint64_t(H), 128, uint64_t(8) * H, uint64_t(H) * I};
    uint32_t box[5] = {128, 8, uint32_t(kFc1BoxPages), uint32_t(kFc1Channels / 8), 2};
    check(encode(&maps->map[Fc1Value], 5, a.fc1, dims, strides, box));
    uint32_t tail[5] = {128, 8, uint32_t(kFc1TailPages), uint32_t(kFc1Channels / 8), 2};
    check(encode(&maps->map[Fc1Tail], 5, a.fc1, dims, strides, tail));
  }
  {
    // FC1 weight scales: [gate/up 2][64 rows of the unit][32 bytes of the K split] (4 KiB, no
    // swizzle).
    uint64_t dims[3] = {uint64_t(H / 32), uint64_t(I), 2};
    uint64_t strides[2] = {uint64_t(H / 32), uint64_t(H / 32) * I};
    uint32_t box[3] = {uint32_t(kFc1Pages * 4), uint32_t(kFc1Channels), 2};
    check(
        encode(&maps->map[Fc1Scale], 3, a.fc1_sf, dims, strides, box, CU_TENSOR_MAP_SWIZZLE_NONE));
  }
  {
    // FC2 weight scales: [128 rows of the tile][16 bytes of the K split] (2 KiB, no swizzle).
    uint64_t dims[2] = {uint64_t(I / 32), uint64_t(H)};
    uint64_t strides[1] = {uint64_t(I / 32)};
    uint32_t box[2] = {uint32_t(kFc2Groups), uint32_t(kTileRows)};
    check(
        encode(&maps->map[Fc2Scale], 2, a.fc2_sf, dims, strides, box, CU_TENSOR_MAP_SWIZZLE_NONE));
  }
  {
    // FC2 box: one K128 panel, [row group 16 of the tile][8 rows][128 bytes] (16 KiB, SW128).
    uint64_t dims[4] = {128, 8, uint64_t(I / 128), uint64_t(H / 8)};
    uint64_t strides[3] = {uint64_t(I), 128, uint64_t(8) * I};
    uint32_t box[4] = {128, 8, 1, uint32_t(kTileRows / 8)};
    check(encode(&maps->map[Fc2Value], 4, a.fc2, dims, strides, box));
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
