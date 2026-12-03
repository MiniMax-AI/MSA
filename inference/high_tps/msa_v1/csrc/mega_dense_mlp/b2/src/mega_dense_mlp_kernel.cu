#include <cuda.h>
#include <cuda_runtime.h>

#include "include/sm100/common/device.cuh"
#include "src/mega_dense_mlp_kernel.hpp"

namespace mega_dense_mlp_b2::kernels {
namespace {

__device__ __forceinline__ size_t parity(uint32_t generation) { return generation & 1u; }
// Weight boxes: the head box (pages 0..kHeadPages - 1), then the tail box, each stored as [16
// eight-row atoms] [the box's pages][1024 bytes] (the TMA walks a row's pages back to back, so its
// DRAM rows are read along their length); page p's 128 rows are the box's sixteen atoms of page p,
// box pages KiB apart.
__device__ __forceinline__ uint8_t *weight_box(uint8_t *smem, int b) {
  return smem + kWeights + (b == 0 ? 0 : kHeadPages * kWeightPageBytes);
}
// SW128 K-major descriptors of weight pages 0 and kHeadPages; page p adds 1024 bytes per page
// within its box.
__device__ __forceinline__ uint64_t weight_desc0(uint8_t *smem) {
  return value_desc(weight_box(smem, 0), kHeadPages * 1024);
}
__device__ __forceinline__ uint64_t weight_desc1(uint8_t *smem) {
  return value_desc(weight_box(smem, 1), (kPages - kHeadPages) * 1024);
}
__device__ __forceinline__ uint64_t weight_desc(uint64_t d0, uint64_t d1, int p) {
  return p < kHeadPages ? d0 + uint64_t(p * (1024 >> 4))
                        : d1 + uint64_t((p - kHeadPages) * (1024 >> 4));
}
// FC1: page 0 in a one-page box requested at CTA entry (the HBM stream starts during the hold),
// pages 1..kPages - 1 in one box after the hold (each weight row's remaining K slice one contiguous
// DRAM run): page p's sixteen atoms are the box's page count KiB apart.
constexpr int kFc1RestBytes = (kPages - 1) * kWeightPageBytes;
__device__ __forceinline__ uint8_t *fc1_rest_box(uint8_t *smem) {
  return smem + kWeights + kWeightPageBytes;
}
__device__ __forceinline__ uint64_t fc1_rest_desc(uint8_t *smem) {
  return value_desc(fc1_rest_box(smem), (kPages - 1) * 1024);
}
__device__ __forceinline__ uint8_t *operand_page(uint8_t *smem, int p) {
  return smem + kOperand + p * kOperandPageBytes;
}
__device__ __forceinline__ uint8_t *scale_panel(uint8_t *smem, int p) {
  return smem + kScalePanels + p * kScalePanelBytes;
}
// SW128 position of 16-byte chunk c of row r in a page (1024-byte atoms of eight 128-byte rows).
__device__ __forceinline__ int swizzled(int r, int c) { return r * 128 + ((c ^ (r & 7)) << 4); }

// ----- prologue: every weight page of the CTA, one barrier per page (the MMAs follow the stream
// page by page) ----- CTA roles by block index: FC2 tiles first, then the FC1 (unit, split) CTAs.
struct Role {
  bool fc1;
  int unit, split, tile;
};
__device__ __forceinline__ Role role_of(int block) {
  int const f = block - kFc2Ctas;
  return Role{block >= kFc2Ctas, f / kFc1Splits, f % kFc1Splits, block};
}

// The barrier of the box that holds page p.
__device__ __forceinline__ uint32_t weight_bar(uint8_t *smem, int p) {
  return smem_address(smem + kBarWeights) + (p < kHeadPages ? 0 : 8);
}

// FC1: the first page (box 0, barrier slot 0) or the rest (box 1, barrier slot 1).
__device__ void request_fc1(KernelArgs const &k, uint8_t *smem, Role const &role, int b) {
  uint32_t const bar = smem_address(smem + kBarWeights) + 8 * b;
  expect_bytes(bar, b == 0 ? kWeightPageBytes : kFc1RestBytes);
  tma_load_5d(b == 0 ? smem + kWeights : fc1_rest_box(smem),
              &k.maps.map[b == 0 ? Fc1Tail : Fc1Value], 0, 0, kPages * role.split + b,
              (kUnitChannels / 8) * role.unit, 0, bar);
}
__device__ void request_weights(KernelArgs const &k, uint8_t *smem, Role const &role) {
#pragma unroll 1
  for (int b = 0; b < kWeightBoxes; ++b) {
    int const p = b == 0 ? 0 : kHeadPages, pages = b == 0 ? kHeadPages : kPages - kHeadPages;
    expect_bytes(weight_bar(smem, p), pages * kWeightPageBytes);
    tma_load_4d_ef(weight_box(smem, b), &k.maps.map[b == 0 ? Fc2Value : Fc2Tail], 0, 0, p,
                   (kTileRows / 8) * role.tile, weight_bar(smem, p));
  }
}

// Producer warps: the A scale codes of the CTA's 128 rows into the native 32x128b panels (column 4
// p + j of every lane quarter holds row 32 j + lane's four K32 codes of page p), straight from
// registers.
__device__ void stage_weight_scales(Args const &a, uint8_t *smem, uint32_t tmem, Role const &role,
                                    int ptid, int column) {
  int const lane = ptid & 31;
  uint4 raw[4][3];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    int const m = 32 * j + lane;
    uint8_t const *row;
    if (role.fc1) {
      size_t const logical =
          size_t(kUnitChannels) * role.unit + (m % kUnitChannels) + (m >= kUnitChannels ? I : 0);
      row = a.fc1_sf + logical * (H / 32) + kGroups * role.split;
    } else {
      row = a.fc2_sf + size_t(kTileRows * role.tile + m) * (I / 32);
    }
#pragma unroll
    for (int v = 0; v < 3; ++v)
      raw[j][v] = *reinterpret_cast<uint4 const *>(row + 16 * v);
  }
  uint32_t const base = tmem + (uint32_t(ptid / 32) << 21) + column;
#pragma unroll
  for (int v = 0; v < 3; ++v) {
    store_tmem8(base + 16 * v, raw[0][v].x, raw[1][v].x, raw[2][v].x, raw[3][v].x, raw[0][v].y,
                raw[1][v].y, raw[2][v].y, raw[3][v].y);
    store_tmem8(base + 16 * v + 8, raw[0][v].z, raw[1][v].z, raw[2][v].z, raw[3][v].z, raw[0][v].w,
                raw[1][v].w, raw[2][v].w, raw[3][v].w);
  }
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncwarp();
  if (lane == 0)
    arrive_bar(smem_address(smem + kBarSfa));
}

// Rows T..31 of every B scale panel are zero (the epilogue reuses these bytes every call): one
// 16-byte store per consumer thread below kPages * (32 - T).
__device__ __forceinline__ void clear_panel_tails(uint8_t *smem, int tid) {
  if (tid < kPages * (32 - T))
    *reinterpret_cast<uint4 *>(scale_panel(smem, tid / (32 - T)) + (T + tid % (32 - T)) * 16) =
        make_uint4(0, 0, 0, 0);
}

// ----- MMA: two issuers split the four independent K32-phase accumulator chains over the twelve
// K128 pages ----- Each issuer first copies the B scale panels into its own TMEM columns
// (tcgen05.cp -> tcgen05.mma of one thread execute in issue order). The MMA stream of one thread is
// the FC1 critical path once the input landed, so it is issued straight-line: descriptors advance
// by constant page strides (16 KiB weight pages, 2 KiB B pages; the 14-bit address field never
// carries for addresses below 256 KiB). Pages 0..kTmemAPages - 1 read A from tensor memory (the
// copier's commits: page 0, then pairs (1, 2), (3, 4), ...), so the input-bound tail of the stream
// reads only the B pages and the last kPages - kTmemAPages weight pages from shared memory.
template <int kHalf> __device__ __forceinline__ void issue(uint8_t *smem, uint32_t tmem) {
  uint32_t const sfb_base = tmem + (kHalf == 0 ? kTmemSfb0 : kTmemSfb1);
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#pragma unroll
  for (int p = 0; p < kPages; ++p)
    copy_scales(sfb_base + 4 * p, scale_desc(scale_panel(smem, p)));
  uint64_t const ad1 = fc1_rest_desc(smem), bd0 = value_desc(operand_page(smem, 0));
  static_assert(kWeights + kPages * kWeightPageBytes <= (1 << 18) &&
                kOperand + kPages * kOperandPageBytes <= (1 << 18));
  wait_bar(smem_address(smem + kBarSfa), 0);
#pragma unroll
  for (int page = 0; page < kPages; ++page) {
    if (page < kTmemAPages && (page == 0 || page % 2 == 1)) {
      wait_bar(smem_address(smem + kBarACopied) + 8 * ((page + 1) / 2), 0);
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    } else if (page == kTmemAPages) {
      wait_bar(smem_address(smem + kBarWeights) + 8, 0); // landed long ago: the copier waited on it
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    }
    uint64_t const bd = bd0 + uint64_t(page * (kOperandPageBytes >> 4));
    uint32_t const sfa = tmem + kTmemSfa + 4 * page, sfb = sfb_base + 4 * page;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      int const kk = kHalf + j;
      uint32_t const word = uint32_t(kk) << 30;
      if (page < kTmemAPages)
        mma_mxf8_ta(tmem + kTmemAcc + 16 * kk, tmem + kTmemA + 8 * (4 * page + kk),
                    bd + uint64_t(kk * 2), sfa | word, sfb | word, page != 0, uint32_t(kk));
      else
        mma_mxf8(tmem + kTmemAcc + 16 * kk, ad1 + uint64_t((page - 1) * (1024 >> 4) + kk * 2),
                 bd + uint64_t(kk * 2), sfa | word, sfb | word, true, uint32_t(kk));
    }
  }
  tc_commit(smem_address(smem + kBarDone));
}

// FC1 weight pages 0..kTmemAPages - 1 into tensor memory as the MMA A operand while the input is
// still in flight: the four producer warps (warp w: TMEM lanes = weight rows 32 w .. 32 w + 31)
// read each row's 128-byte K slice of a page from its SW128 atom and store it to the page's 32
// columns (tcgen05.st: twice the smem rate of tcgen05.cp). Page 0 as soon as its entry box landed,
// then pages 1.. in pairs from the main box; one arrival per warp and pair (after the warp's stores
// completed) releases the issuers' kBarACopied waits.
__device__ __forceinline__ void fill_fc1_page(uint8_t const *row, int x, uint32_t address) {
  uint32_t v[32];
#pragma unroll
  for (int c = 0; c < 8; ++c) {
    uint4 const q = *reinterpret_cast<uint4 const *>(row + ((c ^ x) << 4));
    v[4 * c] = q.x;
    v[4 * c + 1] = q.y;
    v[4 * c + 2] = q.z;
    v[4 * c + 3] = q.w;
  }
  store_tmem32(address, v);
}
__device__ __forceinline__ void fill_fc1_release(uint8_t *smem, int slot, int lane) {
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncwarp();
  if (lane == 0)
    arrive_bar(smem_address(smem + kBarACopied + 8 * slot));
}
__device__ void fill_fc1_weights(uint8_t *smem, uint32_t tmem, int ptid) {
  int const w = ptid >> 5, lane = ptid & 31, r = 32 * w + lane, x = r & 7;
  uint32_t const base = tmem + (uint32_t(w) << 21) + kTmemA;
  wait_bar(smem_address(smem + kBarWeights), 0);
  fill_fc1_page(smem + kWeights + (r >> 3) * 1024 + x * 128, x, base);
  fill_fc1_release(smem, 0, lane);
  uint8_t const *const rest = fc1_rest_box(smem) + (r >> 3) * ((kPages - 1) * 1024) + x * 128;
  wait_bar(smem_address(smem + kBarWeights) + 8, 0);
#pragma unroll 1
  for (int pair = 1; pair <= kTmemAPages / 2; ++pair) {
    int const page = 2 * pair - 1;
    fill_fc1_page(rest + (page - 1) * 1024, x, base + 32 * page);
    fill_fc1_page(rest + page * 1024, x, base + 32 * (page + 1));
    fill_fc1_release(smem, pair, lane);
  }
}

// FC2 weight tile into tensor memory as the MMA A operand, box by box as it lands (one producer
// thread, straight-line copies with constant descriptor strides); a commit per page pair tells the
// issuers that the pair's copies retired.
__device__ __forceinline__ void copy_fc2_weights(uint8_t *smem, uint32_t tmem) {
  uint64_t const ad0 = weight_desc0(smem), ad1 = weight_desc1(smem);
#pragma unroll
  for (int pair = 0; pair < kPages / 2; ++pair) {
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      int const page = 2 * pair + q;
      if (page == 0 || page == kHeadPages) {
        wait_bar(weight_bar(smem, page), 0);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
      }
      uint64_t const ad = weight_desc(ad0, ad1, page);
#pragma unroll
      for (int kk = 0; kk < 4; ++kk)
        copy_rows(tmem + kFc2TmemA + 8 * (4 * page + kk), ad + uint64_t(kk * 2));
    }
    tc_commit(smem_address(smem + kBarACopied + 8 * pair));
  }
}

// FC2 MMAs: issuer h owns page pairs 3 h .. 3 h + 2 (one accumulator), A from tensor memory, B from
// the pages; each pair is multiplied as soon as its weights are in TMEM and its intermediate pages
// are in shared memory.
constexpr int kMidWarps = kPages / 2; // warp w < kMidWarps receives intermediate page pair w
template <int kH> __device__ __forceinline__ void issue_fc2(uint8_t *smem, uint32_t tmem) {
  constexpr int kPairs = kMidWarps / 2;
  uint32_t const acc = tmem + kFc2TmemAcc + 16 * kH;
  // Straight-line per pair once both its operands are ready: constant descriptor strides (2 KiB B
  // pages, 512-byte scale panels).
  uint64_t const bd0 = value_desc(operand_page(smem, 0)), sd0 = scale_desc(scale_panel(smem, 0));
  wait_bar(smem_address(smem + kBarSfa), 0);
#pragma unroll
  for (int j = 0; j < kPairs; ++j) {
    int const pair = kPairs * kH + j;
    wait_bar(smem_address(smem + kBarACopied + 8 * pair), 0);
    wait_bar(smem_address(smem + kBarMid + 8 * pair), 0);
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      int const p = 2 * pair + q;
      copy_scales(tmem + kFc2TmemSfb + 4 * p, sd0 + uint64_t(p * (kScalePanelBytes >> 4)));
    }
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      int const p = 2 * pair + q;
      uint64_t const bd = bd0 + uint64_t(p * (kOperandPageBytes >> 4));
      uint32_t const sfa = tmem + kFc2TmemSfa + 4 * p, sfb = tmem + kFc2TmemSfb + 4 * p;
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        uint32_t const word = uint32_t(kk) << 30;
        mma_mxf8_ta(acc, tmem + kFc2TmemA + 8 * (4 * p + kk), bd + uint64_t(kk * 2), sfa | word,
                    sfb | word, j != 0 || q != 0 || kk != 0, uint32_t(kk));
      }
    }
  }
  tc_commit(smem_address(smem + kBarDone));
}

// Warp w's accumulator rows 32 (w % 4) + lane for call tokens 8 (w / 4) .. + 7: the fixed-order sum
// of the chains.
__device__ __forceinline__ void load_accumulator(uint8_t *smem, uint32_t tmem, int tid,
                                                 float (&v)[8]) {
  wait_bar(smem_address(smem + kBarDone), 0);
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  int const warp = tid >> 5;
  float p[4][8];
  uint32_t const address = tmem + (uint32_t(warp & 3) << 21) + kTmemAcc + 8 * (warp >> 2);
#pragma unroll
  for (int chain = 0; chain < 4; ++chain)
    load_acc8(address + 16 * chain, p[chain]);
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
  for (int i = 0; i < 8; ++i)
    v[i] = (p[0][i] + p[1][i]) + (p[2][i] + p[3][i]);
}

// ----- FC1 CTA (unit u, split s): B operand = the call tokens' MXFP8 rows over K 1536 s .. 1536 s
// + 1535 ----- This group's eight tokens are quantized here from the hidden rows (warp w: token w,
// lane j: four values of each K128 page); the peer group's arrive as LL words from rank ^ 4.
__device__ void quantize_own(Args const &a, uint8_t *smem, uint2 const (&raw)[kPages], int tid,
                             int group) {
  int const warp = tid >> 5, lane = tid & 31, row = Q * group + warp;
#pragma unroll
  for (int p = 0; p < kPages; ++p) {
    float const x[4] = {m3::bf16(uint16_t(raw[p].x & 0xffffu)), m3::bf16(uint16_t(raw[p].x >> 16)),
                        m3::bf16(uint16_t(raw[p].y & 0xffffu)), m3::bf16(uint16_t(raw[p].y >> 16))};
    uint8_t scale;
    uint32_t const codes = quantize4(x, scale);
    *reinterpret_cast<uint32_t *>(operand_page(smem, p) + swizzled(row, lane >> 2) +
                                  4 * (lane & 3)) = codes;
    uint32_t scales = uint32_t(scale) << (8 * (lane >> 3));
    scales |= __shfl_xor_sync(0xffffffffu, scales, 8);
    scales |= __shfl_xor_sync(0xffffffffu, scales, 16);
    if (lane == 0)
      *reinterpret_cast<uint4 *>(scale_panel(smem, p) + row * 16) = make_uint4(scales, 0u, 0u, 0u);
  }
}

// Peer task (token i, 32-byte chunk c of the split's 96): three per consumer thread; one sample
// poller per warp.
__device__ __forceinline__ uint8_t const *peer_source(uint8_t const *ll, int task, int peer_group,
                                                      int split) {
  int const i = task / 96, c = task % 96;
  return ll + (size_t(Q * peer_group + i) * (H / 4) + (kFc1K / 4) * split + 4 * c) * 8;
}

__device__ void receive_peer(Args const &a, uint8_t *smem, int tid, int group, int split,
                             uint32_t generation) {
  int const peer_group = group ^ 1;
  uint8_t const *const ll = own_arena(a) + kLLInput + parity(generation) * kLLInputBytes;
  // Gate: warp 0 samples the first chunk of every third of the 96 peer pack tasks (token i, K128
  // block b) of the split, one per lane (all eight tokens), so few loads compete with the weight
  // stream; the bulk reads follow the consumer barrier and poll every word themselves. The gate
  // also opens once the CTA's main weight box landed: its polls no longer compete with that stream.
  if (tid < 32) {
    quorum_tag24_sys_or<1>(
        [&](int) {
          int const x = 3 * tid, i = x / kPages, b = kPages * split + x % kPages;
          return ll + (size_t(Q * peer_group + i) * (H / 4) + 32 * b) * 8;
        },
        generation, 16, smem_address(smem + kBarWeights) + 8);
  }
  consumer_sync();
  uint4 data[3], tags[3];
  gather_tag24_sys(
      data, tags, [&](int r) { return peer_source(ll, tid + kConsumers * r, peer_group, split); },
      generation);
#pragma unroll
  for (int r = 0; r < 3; ++r) {
    int const task = tid + kConsumers * r, i = task / 96, c = task % 96;
    *reinterpret_cast<uint4 *>(operand_page(smem, c / 8) + swizzled(Q * peer_group + i, c % 8)) =
        data[r];
    // Token row Q g' + i's code of group (c % 8) / 2 of page c / 8 (both halves of the group store
    // the same byte; the panel's other words are never read by the N16 MMAs).
    scale_panel(smem, c / 8)[(Q * peer_group + i) * 16 + ((c % 8) >> 1)] = uint8_t(tags[r].x >> 24);
  }
}

// FC1 epilogue: owner split d (tokens 4 d .. 4 d + 3) receives the three other splits' partials of
// its tokens as LL words [unit][d][source][token][row] (one FP32 each, so a lane polls exactly the
// values it sums) and keeps its own in shared memory.
__device__ __forceinline__ uint8_t *red1_word(uint8_t *arena, int unit, int owner, int source,
                                              int token, int row) {
  return arena + kLLRed1 + size_t(unit) * kLLRed1UnitBytes +
         ((size_t(owner * kFc1Splits + source) * 4 + token) * 128 + row) * 8;
}

__device__ void fc1_epilogue(Args const &a, uint8_t *smem, uint32_t tmem, int tid, int unit,
                             int split, uint32_t generation) {
  float v[8];
  load_accumulator(smem, tmem, tid, v);
  // The own partials below overwrite scale panels 0..3, which both issuers' tcgen05.cp read through
  // the async proxy. The kBarDone wait in load_accumulator observed that those copies completed,
  // but tcgen05 completion implies no generic-async proxy fence: order the async-proxy reads before
  // this thread's generic stores.
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  int const warp = tid >> 5, lane = tid & 31, row = 32 * (warp & 3) + lane, half = warp >> 2;
  uint8_t *const arena = own_arena(a);
  float *const own = reinterpret_cast<float *>(smem + kOwnPartial); // [128 rows][4 owned tokens]
#pragma unroll
  for (int e = 0; e < 2; ++e) {
    int const owner = 2 * half + e;
    if (owner == split) {
      *reinterpret_cast<float4 *>(own + row * 4) =
          make_float4(v[4 * e], v[4 * e + 1], v[4 * e + 2], v[4 * e + 3]);
    } else {
#pragma unroll
      for (int t = 0; t < 4; ++t)
        st_ll1_gpu(red1_word(arena, unit, owner, split, t, row), __float_as_uint(v[4 * e + t]),
                   generation);
    }
  }
  // The own partials cross warps through shared memory; every TMEM access of the CTA retired with
  // the loads above.
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  consumer_sync();
  // Warp w: owned token lt = w / 2, channel group g = w % 2; lane c: gate row 32 g + c, up row 64 +
  // 32 g + c.
  int const lt = warp >> 1, g = warp & 1;
  int const gate_row = 32 * g + lane, up_row = 64 + 32 * g + lane;
  // The three other splits' words: r = 2 o + (0 gate, 1 up) for the o-th other split.
  // Point-to-point records (one reader each): every lane polls its own words directly.
  uint64_t x[6];
  gather_ll1_gpu(
      x,
      [&](int r) {
        int const o = r >> 1, source = o + (o >= split);
        return red1_word(arena, unit, split, source, lt, (r & 1) ? up_row : gate_row);
      },
      generation);
  float gate = 0.f, up = 0.f;
#pragma unroll
  for (int source = 0; source < kFc1Splits; ++source) {
    float pg, pu;
    if (source == split) {
      pg = own[gate_row * 4 + lt];
      pu = own[up_row * 4 + lt];
    } else {
      // Source's words sit at o = source (source < split) or o = source - 1 (source > split).
      int const kBelow = source < 3 ? source : 2, kAbove = source > 0 ? source - 1 : 0;
      uint64_t const xg = source < split ? x[2 * kBelow] : x[2 * kAbove];
      uint64_t const xu = source < split ? x[2 * kBelow + 1] : x[2 * kAbove + 1];
      pg = __uint_as_float(uint32_t(xg));
      pu = __uint_as_float(uint32_t(xu));
    }
    // The fixed split order ((p0 + p1) + p2) + p3, whichever split owns the token.
    if (source == 0) {
      gate = pg;
      up = pu;
    } else {
      gate += pg;
      up += pu;
    }
  }
  uint8_t code, scale;
  quantize_group(activation(gate, up), code, scale);
  // Intermediate group G = 2 unit + g of call token 4 split + lt: eight words of four codes, each
  // carrying the group's scale code in its tag.
  int const token = 4 * split + lt, G = 2 * unit + g;
  uint32_t word = uint32_t(code) << (8 * (lane & 3));
  word |= __shfl_xor_sync(0xffffffffu, word, 1);
  word |= __shfl_xor_sync(0xffffffffu, word, 2);
  if ((lane & 3) == 0)
    st_mid_gpu(arena + kLLMid + ((size_t(token) * kGroups + G) * 8 + (lane >> 2)) * 8, word, scale,
               generation);
  // TMEM is free since the barrier above (every warp's loads retired before it): release it off the
  // critical path.
  if (warp == 0) {
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    tmem_free(tmem, kTmemColumns);
  }
}

// ----- FC2 CTA (tile t): this group's rows go to the peer rank first, then B = the intermediate
// over full K ----- Pack warp task (i, b) = (token i of this group, columns 128 b .. 128 b + 127):
// 384 tasks, one per consumer warp of the 48 FC2 CTAs; lane j quantizes four columns into one LL
// word, lane 0 also writes the four scale codes.
constexpr int kPackTasks = Q * (H / 128);
static_assert(kPackTasks == kFc2Ctas * (kConsumers / 32));

__device__ void pack_peer(Args const &a, uint2 raw, int task, int lane, int group,
                          uint32_t generation) {
  int const i = task / (H / 128), b = task % (H / 128);
  float const x[4] = {m3::bf16(uint16_t(raw.x & 0xffffu)), m3::bf16(uint16_t(raw.x >> 16)),
                      m3::bf16(uint16_t(raw.y & 0xffffu)), m3::bf16(uint16_t(raw.y >> 16))};
  uint8_t scale;
  uint32_t const codes = quantize4(x, scale);
  size_t const token = size_t(Q * group + i);
  uint8_t *const peer = a.arena[a.rank ^ GROUP_RANKS];
  // Lane j's four codes with its 32-value group's scale code (lanes 8 k .. 8 k + 7 share group k)
  // in the tag.
  st_tag24_sys(peer + kLLInput + parity(generation) * kLLInputBytes +
                   (token * (H / 4) + 32 * b + lane) * 8,
               codes, scale, generation);
}

// Intermediate page pair w (channels 256 w .. 256 w + 255 = units 4 w .. 4 w + 3) of warp w <
// kMidWarps: lane l reads vectors l + 32 m (m < 8: page 2 w + m / 4, token, 32-byte chunk of 16
// codes = half a group, whose tags carry the group's scale code).

__device__ void receive_mid(Args const &a, uint8_t *smem, int warp, int lane, uint32_t generation) {
  uint8_t const *const arena = own_arena(a);
  // Rows T..31 of the pair's two B scale panels are zero (shared memory is not initialized).
  *reinterpret_cast<uint4 *>(scale_panel(smem, 2 * warp + (lane >> 4)) + (T + (lane & 15)) * 16) =
      make_uint4(0, 0, 0, 0);
  // Poll the intermediate only once the head weight box (pages 0..kHeadPages - 1) landed in shared
  // memory: the 192 receiving lanes of every FC2 CTA stay off the L2 while most of the weight
  // stream is in flight, and the pairs of the short tail box gather their intermediate while that
  // box still lands, so its MMAs wait only for the TMEM copies. (The weight boxes depend only on
  // the HBM stream and the peer input, never on the intermediate.)
  wait_bar(weight_bar(smem, 0), 0);
  // Every lane polls its own records directly (no owner quorum gate: the head box landing already
  // keeps these polls off the L2 during most of the weight stream).
  uint4 data[8], tags[8];
  gather_mid_gpu(
      data, tags,
      [&](int m) {
        int const i = lane + 32 * m, page = 2 * warp + (i >> 7), t = (i & 127) >> 3,
                  c = 8 * page + (i & 7);
        return arena + kLLMid + (size_t(t) * kGroups * 8 + 4 * c) * 8;
      },
      generation);
#pragma unroll
  for (int m = 0; m < 8; ++m) {
    int const i = lane + 32 * m, page = 2 * warp + (i >> 7), t = (i & 127) >> 3;
    *reinterpret_cast<uint4 *>(operand_page(smem, page) + swizzled(t, i & 7)) = data[m];
    // Token t's code of group (i & 7) / 2 of the page: byte (i & 7) / 2 of panel row t (both halves
    // of the group store the same byte; the panel's other words are never read by the N16 MMAs).
    scale_panel(smem, page)[t * 16 + ((i & 7) >> 1)] = uint8_t(tags[m].x >> 24);
  }
  // B pages and scale panels: async proxy reads after the warp's arrival (every lane fences its own
  // stores, the warp barrier orders them before lane 0's release arrival).
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncwarp();
  if (lane == 0)
    arrive_bar(smem_address(smem + kBarMid + 8 * warp));
}

// Combine word of tile t from sender q: chunk c (tokens 4 c .. 4 c + 3) of row r; a row's two
// chunks are one 16-byte record, so a sender pushes each row with one vector store per destination.
__device__ __forceinline__ size_t combine_chunk(int tile, int sender, int chunk, int row) {
  return ((size_t(tile * WORLD + sender) * kTileRows + row) * 2 + chunk) * 8;
}

// FC2 epilogue: this rank's BF16 partial of the tile, pushed to the four ranks of each token's
// group straight from the accumulator registers (thread = one row of one group's eight tokens: two
// self-validating 64-bit chunks, one 16-byte store per destination); then this group's eight tokens
// reduced over the eight senders in rank order plus the residual (thread = one row, four tokens).
__device__ void fc2_epilogue(Args const &a, uint8_t *smem, uint32_t tmem, int tid, int tile,
                             uint32_t generation, uint16_t const (&residual)[4]) {
  float v[8];
  int const warp = tid >> 5, lane = tid & 31, row = 32 * (warp & 3) + lane, half = warp >> 2;
  {
    wait_bar(smem_address(smem + kBarDone), 0);
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    float p[2][8];
    uint32_t const address = tmem + (uint32_t(warp & 3) << 21) + kFc2TmemAcc + 8 * half;
#pragma unroll
    for (int chain = 0; chain < 2; ++chain)
      load_acc8(address + 16 * chain, p[chain]);
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
    for (int i = 0; i < 8; ++i)
      v[i] = p[0][i] + p[1][i];
  }
  uint8_t *const arena = own_arena(a);
  size_t const combine = kLLCombine + parity(generation) * kLLCombineBytes;
  // Push: chunk c = tokens 4 c .. 4 c + 3 of this row (four BF16, the first token in the low bits)
  // as one self-validating complement word per destination.
  {
    uint64_t const w0 = combine_word(bf16x2_rn(v[1], v[0]), bf16x2_rn(v[3], v[2]));
    uint64_t const w1 = combine_word(bf16x2_rn(v[5], v[4]), bf16x2_rn(v[7], v[6]));
    // Destination order rotated by sender and tile, so the 384 senders of a group do not all start
    // on one rank.
#pragma unroll
    for (int x = 0; x < GROUP_RANKS; ++x) {
      int const d = (x + a.rank + tile) & (GROUP_RANKS - 1);
      st_w2_sys(a.arena[GROUP_RANKS * half + d] + combine + combine_chunk(tile, a.rank, 0, row), w0,
                w1);
    }
  }
  // Every TMEM access of the CTA retired (the accumulator loads above, the MMAs and copies before
  // kBarDone): warp 0 frees it once every warp's loads are done; the other warps only arrive and go
  // straight on to the reduce.
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  if (warp == 0) {
    asm volatile("bar.sync 4,256;" ::: "memory");
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    tmem_free(tmem, kTmemColumnsFc2);
  } else {
    asm volatile("bar.arrive 4,256;" ::: "memory");
  }
  // Reduce: row r, chunk c (this group's tokens 4 c .. 4 c + 3); point-to-point words, every thread
  // polls its own eight chunks, then stores each back to 0 (it is that word's only reader) after
  // its output.
  int const r = tid >> 1, c = tid & 1;
  uint64_t w[WORLD];
  gather_c_sys(w, [&](int q) { return arena + combine + combine_chunk(tile, q, c, r); });
  uint32_t lo[WORLD], hi[WORLD];
#pragma unroll
  for (int q = 0; q < WORLD; ++q) {
    uint64_t const chunk = ~w[q];
    lo[q] = uint32_t(chunk);
    hi[q] = uint32_t(chunk >> 32);
  }
  uint32_t const out_lo = reduce_pair(lo, m3::bf16(residual[0]), m3::bf16(residual[1]));
  uint32_t const out_hi = reduce_pair(hi, m3::bf16(residual[2]), m3::bf16(residual[3]));
  uint16_t *const dst = a.out + size_t(4 * c) * H + size_t(kTileRows) * tile + r;
  dst[0] = uint16_t(out_lo & 0xffffu);
  dst[size_t(H)] = uint16_t(out_lo >> 16);
  dst[size_t(2) * H] = uint16_t(out_hi & 0xffffu);
  dst[size_t(3) * H] = uint16_t(out_hi >> 16);
#pragma unroll
  for (int q = 0; q < WORLD; ++q)
    st_w1_sys(arena + combine + combine_chunk(tile, q, c, r), 0);
}

} // namespace

__global__ __launch_bounds__(kThreads,
                             1) void dense_mlp_kernel(const __grid_constant__ KernelArgs k) {
  extern __shared__ __align__(1024) uint8_t smem[];
  Args const &a = k.a;
  int const tid = int(threadIdx.x), block = int(blockIdx.x), warp = tid >> 5, lane = tid & 31;
  int const group = a.rank / GROUP_RANKS;
  Role const role = role_of(block);
  bool const fc1 = role.fc1;
  int const unit = role.unit, split = role.split, tile = role.tile;
  if (tid == kConsumers + 96) {
    // The tensor map fetch overlaps the barrier setup; FC1 weights stream right after their page
    // barriers exist.
    prefetch_map(&k.maps.map[fc1 ? Fc1Value : Fc2Value]);
    prefetch_map(&k.maps.map[fc1 ? Fc1Tail : Fc2Tail]);
    for (int b = 0; b < kWeightBoxes; ++b)
      init_bar(smem_address(smem + kBarWeights + 8 * b), 1); // the TMA issuer's expect_tx arrival
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    // FC1 weights stream kFc1Hold cycles after entry: the call's latency-critical entry loads (the
    // packers' hidden rows and generation lines, the head of the input exchange) reach HBM ahead of
    // the 18.9 MB weight stream instead of queuing behind it. FC2 weights follow once the peer's
    // input arrives (FC1 needs them first).
    if (fc1) {
      request_fc1(k, smem, role, 0);
      long long const t0 = clock64();
      while (clock64() - t0 < kFc1Hold) {
      }
      request_fc1(k, smem, role, 1);
    }
    init_bar(smem_address(smem + kBarSfa), 4);  // four producer warps
    init_bar(smem_address(smem + kBarDone), 2); // both issuers' final commits
    for (int pair = 0; pair < kPages / 2; ++pair) {
      // FC2: the weight copier's commit per page pair; FC1: the four producer warps per filled page
      // (0) or pair.
      init_bar(smem_address(smem + kBarACopied + 8 * pair), fc1 ? 4 : 1);
      init_bar(smem_address(smem + kBarMid + 8 * pair),
               1); // FC2: the pair's receiving warp (lane 0)
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  // Call inputs that do not depend on the generation are requested before the CTA barrier.
  uint2 raw[kPages];
  uint16_t residual[4] = {0, 0, 0, 0};
  if (tid < kConsumers) {
    if (fc1) {
#pragma unroll
      for (int p = 0; p < kPages; ++p)
        raw[p] = *reinterpret_cast<uint2 const *>(a.post_attention_norm + size_t(warp) * H +
                                                  kFc1K * split + 128 * p + 4 * lane);
    } else {
      int const task = tile * (kConsumers / 32) + warp;
      raw[0] =
          *reinterpret_cast<uint2 const *>(a.post_attention_norm + size_t(task / (H / 128)) * H +
                                           128 * (task % (H / 128)) + 4 * lane);
      // The reduce role's residual: row tid / 2 of the tile for this group's tokens 4 c .. 4 c + 3,
      // c = tid % 2.
      uint16_t const *const res =
          a.attention_residual + size_t(4 * (tid & 1)) * H + size_t(kTileRows) * tile + (tid >> 1);
#pragma unroll
      for (int j = 0; j < 4; ++j)
        residual[j] = res[size_t(j) * H];
    }
  }
  if (!fc1 && tid < kConsumers) {
    // This group's rows go to the peer group first (the head of the critical path): every consumer
    // reads the CTA's generation line itself instead of waiting for the CTA barrier (the line is
    // advanced only after that barrier).
    uint32_t const early = load_relaxed_gpu(line(own_arena(a), kGenerations, block)) + 1u;
    pack_peer(a, raw[0], tile * (kConsumers / 32) + warp, lane, group, early);
  }
  if (tid == 0) {
    // One launch per call advances this CTA's generation once; every rank's CTAs agree on it.
    *reinterpret_cast<uint32_t *>(smem + kGenerationSlot) =
        load_relaxed_gpu(line(own_arena(a), kGenerations, block)) + 1u;
  }
  if (tid < 32) {
    tmem_alloc(smem_address(smem + kTmemSlot), fc1 ? kTmemColumns : kTmemColumnsFc2);
    tmem_relinquish();
  }
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  uint32_t const generation = *reinterpret_cast<uint32_t const *>(smem + kGenerationSlot);
  uint32_t const tmem = *reinterpret_cast<uint32_t const *>(smem + kTmemSlot);
  // Only this CTA reads its line, at entry before the barrier above: the advanced value is stored
  // back right away.
  if (tid == 0)
    *line(own_arena(a), kGenerations, block) = generation;
  if (tid >= kConsumers) {
    int const ptid = tid - kConsumers;
    stage_weight_scales(a, smem, tmem, role, ptid, fc1 ? kTmemSfa : kFc2TmemSfa);
    if (!fc1 && ptid == 96) {
      // A sample of the peer's input marks the end of the FC1 input exchange (tile t samples token
      // t % 8's block 47 - t / 8: one line per tile).
      poll_tag24_sys(own_arena(a) + kLLInput + parity(generation) * kLLInputBytes +
                         (size_t(Q * (group ^ 1) + role.tile % Q) * (H / 4) +
                          32 * (H / 128 - 1 - role.tile / Q) + 30) *
                             8,
                     generation);
      // The FC1 stream is still landing when the peer input arrives: hold the FC2 tile back briefly
      // so FC1 owns the HBM bandwidth a little longer (FC2 is needed only after the FC1 epilogue
      // and two handoffs).
      long long const t0 = clock64();
      while (clock64() - t0 < 200) {
      }
      request_weights(k, smem, role);
    }
    if (fc1)
      fill_fc1_weights(smem, tmem, ptid);
    else if (ptid == 64)
      copy_fc2_weights(smem, tmem);
  } else if (fc1) {
    quantize_own(a, smem, raw, tid, group);
    receive_peer(a, smem, tid, group, split, generation);
    clear_panel_tails(smem, tid);
    asm volatile("fence.proxy.async.shared::cta;" ::
                     : "memory"); // B pages and scale panels: async proxy reads
    consumer_sync();
    if (warp == 0 && elect_one())
      issue<0>(smem, tmem);
    else if (warp == 2 && elect_one())
      issue<2>(smem, tmem);
    __syncwarp(); // the epilogue's TMEM loads are warp-collective
    fc1_epilogue(a, smem, tmem, tid, unit, split, generation);
  } else {
    if (warp < kMidWarps)
      receive_mid(a, smem, warp, lane, generation);
    else if (warp == kMidWarps && elect_one())
      issue_fc2<0>(smem, tmem);
    else if (warp == kMidWarps + 1 && elect_one())
      issue_fc2<1>(smem, tmem);
    __syncwarp();
    fc2_epilogue(a, smem, tmem, tid, tile, generation, residual);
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
  {
    // FC1: {K128 bytes, eight rows, K128 page, eight-row group, gate | up}: a unit's box is its 16
    // atoms (8 gate, 8 up) x all kPages pages, each atom's pages back to back (a row's whole K
    // slice is one contiguous run).
    uint64_t dims[5] = {128, 8, uint64_t(H / 128), uint64_t(I / 8), 2};
    uint64_t strides[4] = {uint64_t(H), 128, uint64_t(8) * H, uint64_t(H) * I};
    uint32_t box[5] = {128, 8, uint32_t(kPages - 1), uint32_t(kUnitChannels / 8), 2};
    check(encode(&maps->map[Fc1Value], 5, a.fc1, dims, strides, box)); // pages 1..kPages - 1
    box[2] = 1;
    check(encode(&maps->map[Fc1Tail], 5, a.fc1, dims, strides, box)); // page 0, requested at entry
  }
  {
    // FC2: {K128 bytes, eight rows, K128 page, eight-row group}: a tile's 16 atoms x the box's
    // pages.
    uint64_t dims[4] = {128, 8, uint64_t(I / 128), uint64_t(H / 8)};
    uint64_t strides[3] = {uint64_t(I), 128, uint64_t(8) * I};
    uint32_t box[4] = {128, 8, uint32_t(kHeadPages), uint32_t(kTileRows / 8)};
    check(encode(&maps->map[Fc2Value], 4, a.fc2, dims, strides, box));
    box[2] = uint32_t(kPages - kHeadPages);
    check(encode(&maps->map[Fc2Tail], 4, a.fc2, dims, strides, box));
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

// One cooperative launch: every CTA waits on peer CTAs and peer ranks, so co-residency is required.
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
} // namespace mega_dense_mlp_b2::kernels
