#pragma once
// NORM of the rank-0 multi-request index kernel: the call's activation token image (the B operand
// of the PROJ units: codes [56 K blocks][kNCap][128 B], UE8M0 scales [28 pages][kNCap][8 B],
// indexer_batch_abi.h) from the index layer's input rows.
// Item (request b, half h, slice s), 2 B s_n items per call (s_n = policy::norm_slices(N)), in
// request order; consumer warp w handles token 8 b + 4 h + w % 4 and half w / 4 of the slice's
// kG / s_n K32 groups. The token's two warps reduce its whole row (the staged path: each chains one
// half of every record, the 64 partials meet in shared memory; the register path: each warp the
// whole row), so the result does not depend on s_n. The carrier (lookahead) path stages the item's
// four rows and its gamma slice in shared memory by bulk copies and runs compact loops over them
// (norm_item; the loops are out of line, norm_item_staged, so that consumer warps 4..7 can run them
// once dry during the entry -- norm_item_dry -- and the item finds its instruction lines warm; the
// consumers run their NORM items in the launch's register budget). The staged path codes whole K32
// groups per lane (lane-local amax); the register path keeps quant4's eight-lane groups. Both give
// the same codes and scale bytes.
//   lookahead: z = the carrier row x_idx, behind the predecessor MoE's NORM stamp of the token when
//     there is a predecessor (the carrier can be that MoE's residual row);
//   otherwise: z = x + residual in FP32; x from the predecessor MoE's all-gather packets
//     (moe_packet_input.cuh, the header-generation reader) or, without a predecessor, from the x
//     rows; the residual rows behind the token's NORM stamp.
//   Every thread that reads a token's rows acquires the token's NORM stamp itself (wait_residual;
//   the staged path: the lane that issues the row's bulk copy, then fence.proxy.async.global).
// Arithmetic (the single-request stack's index NORM in its order,
// ia_moe_q8_tp7/csrc/include/sm103/indexer_ia_m3_proj.cuh): the sum of squares in 64 x 4 chains
// (chain (v, j) adds the squares of the elements 4 v + 256 i + j, i = 0 .. 27, in i order; the
// partial of v is ((c0 + c1) + c2) + c3), the torch tree mean of the 64 partials, the Gemma
// rs = rsqrt(mean + eps); y = (z rs)(1 + gamma) rounded to BF16; per K32 group the MX exponent e of
// the BF16 amax, the E4M3 codes of y 2^-e (satfinite; 0 when e = -127) and the scale byte e + 127.
// Lane l of a warp holds the chains (2 l, j) and (2 l + 1, j), j = 0 .. 3: they are the columns
// 8 m .. 8 m + 7 of the 16-B records m = l + 32 i, so one record per step keeps every chain's
// order. Readiness: each item adds one to its request's xq ticket (red.release.gpu.add: no returned
// value; the call's protocol word stamp_x[b] = epoch is stored by the call's last CTA at its exit,
// indexer_batch_body.cuh); the PROJ producer of a pass polls the tickets of the pass's requests
// until each holds 2 s_n (norm_pass_ready: relaxed polls, then fence.acquire.gpu: the acquire of
// the arrivals' release sequence). The tickets keep their count until the call's last CTA resets
// them at its exit (indexer_batch_body.cuh, cta_exit).
#include <cuda_bf16.h>

#include "indexer_batch_shape.cuh"
#include "indexer_ia_m3_quant.cuh"
#include "indexer_ia_m3_sync.cuh"
#include "indexer_tc_layout.h"
#include "moe_packet_input.cuh"

namespace m3idxb {
namespace norm {

static_assert(m3ia::moe_input::kHeaderGenerationReader, "the multi-request packet reader");

struct NormArgs {
  const __nv_bfloat16 *x_idx;       // lookahead: the carrier rows [N][kH]
  const __nv_bfloat16 *x;           // non-lookahead without a predecessor: the hidden rows [N][kH]
  const __nv_bfloat16 *residual;    // non-lookahead: the residual rows [N][kH]
  const uint8_t *moe_ag;            // the predecessor MoE's arena (packets, NORM stamps); nullptr
  const __nv_bfloat16 *input_gamma; // [kH]
  uint8_t *img_codes;               // the call's token image: codes
  uint8_t *img_scales;              //   and scales
  uint32_t *ticket_x;               // [kMaxB] items of the call, reset by the last
  uint32_t *stamp_x;                // [kMaxB]
  uint32_t *claim;                  // NORM claim word of the call
  uint32_t epoch;                   // the call's epoch (stamp value)
  uint32_t input_epoch;             // the predecessor MoE's epoch (its packets and stamps)
  int lookahead;
};

constexpr unsigned kFull = 0xffffffffu;
constexpr int kRowRecords = kH / 8;           // 16-B records of a row
constexpr int kChainSteps = kRowRecords / 32; // records per lane
constexpr int kRowGroups = kH / 32;           // K32 groups of a row
static_assert(kChainSteps == 28 && (kH / 4) / 64 == kChainSteps &&
                  m3idx::torch_reduce_bw(kTokensPerRequest, kH) == 64,
              "the 64-chain reduction of a row (the single-request NORM layout)");
static_assert(m3ia::moe_input::kRowPages == kH / 64 && kRowRecords == 32 * kChainSteps,
              "eight-lane groups read page 4 i + l / 8 = records 32 i + l");

// The MX exponent of a BF16 amax (as in the single-request stack's index NORM).
__device__ __forceinline__ int mx_exponent_bf16_bits(uint32_t b) {
  const int be = int((b >> 7) & 0xffu);
  if (be == 0)
    return -127;
  int e = (be - 127) - 8 + int((b & 0x7fu) > 0x60u);
  return e < -127 ? -127 : (e > 127 ? 127 : e);
}

__device__ __forceinline__ void unpack8(const uint4 &u, float (&v)[8]) {
  const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    v[2 * k] = m3idx::bf16_lo(w[k]);
    v[2 * k + 1] = m3idx::bf16_hi(w[k]);
  }
}

// One warp, the whole row of token tok: the Gemma rs of z (every lane returns it).
__device__ __forceinline__ float row_rs(const NormArgs &a, int tok, int lane) {
  const size_t row = size_t(tok) * kH;
  float c[8];
#pragma unroll
  for (int k = 0; k < 8; ++k)
    c[k] = 0.f;
  if (a.lookahead != 0) {
    // the carrier row: every record of a batch in flight before the chains consume them in i order
    constexpr int kBatch = kChainSteps / 2;
    const uint4 *src = reinterpret_cast<const uint4 *>(a.x_idx + row) + lane;
#pragma unroll
    for (int i0 = 0; i0 < kChainSteps; i0 += kBatch) {
      uint4 rec[kBatch];
#pragma unroll
      for (int i = 0; i < kBatch; ++i)
        rec[i] = __ldcg(src + 32 * (i0 + i));
#pragma unroll
      for (int i = 0; i < kBatch; ++i) {
        float v[8];
        unpack8(rec[i], v);
#pragma unroll
        for (int k = 0; k < 8; ++k)
          c[k] = __fadd_rn(c[k], __fmul_rn(v[k], v[k]));
      }
    }
  } else {
#pragma unroll 4
    for (int i = 0; i < kChainSteps; ++i) {
      const int m = lane + 32 * i;
      float v[8];
      {
        const uint4 xr = a.moe_ag != nullptr
                             ? m3ia::moe_input::hidden8_group(a.moe_ag, a.input_epoch, tok,
                                                              4 * i + (lane >> 3), true)
                             : __ldcg(reinterpret_cast<const uint4 *>(a.x + row) + m);
        float r[8];
        unpack8(xr, v);
        unpack8(__ldcg(reinterpret_cast<const uint4 *>(a.residual + row) + m), r);
#pragma unroll
        for (int k = 0; k < 8; ++k)
          v[k] = __fadd_rn(v[k], r[k]);
      }
#pragma unroll
      for (int k = 0; k < 8; ++k)
        c[k] = __fadd_rn(c[k], __fmul_rn(v[k], v[k]));
    }
  }
  // partials of v = 2 lane (columns 0..3 of the records) and v = 2 lane + 1 (columns 4..7)
  const float p0 = __fadd_rn(__fadd_rn(__fadd_rn(c[0], c[1]), c[2]), c[3]);
  const float p1 = __fadd_rn(__fadd_rn(__fadd_rn(c[4], c[5]), c[6]), c[7]);
  // the tree input of lane: partial(lane) + partial(lane + 32), held by lanes lane / 2 and
  // 16 + lane / 2
  const float a0 = __shfl_sync(kFull, p0, lane >> 1), a1 = __shfl_sync(kFull, p1, lane >> 1);
  const float b0 = __shfl_sync(kFull, p0, 16 + (lane >> 1)),
              b1 = __shfl_sync(kFull, p1, 16 + (lane >> 1));
  const float pv = (lane & 1) ? a1 : a0, pw = (lane & 1) ? b1 : b0;
  return m3idx::gemma_rs_mean(m3idx::torch_tree_mean<kH>(__fadd_rn(pv, pw), lane),
                              m3idx::kRmsNormEps);
}

// One warp, one step of row_quant: the four columns col .. col + 3 of lane (z, gamma words gg)
// coded into the token image (the group's amax over its eight lanes).
__device__ __forceinline__ void quant4(const NormArgs &a, int tok, int col, const float (&z)[4],
                                       const uint2 &gg, float rs, int qlane) {
  const float w0 = __fadd_rn(1.f, m3idx::bf16_lo(gg.x)), w1 = __fadd_rn(1.f, m3idx::bf16_hi(gg.x));
  const float w2 = __fadd_rn(1.f, m3idx::bf16_lo(gg.y)), w3 = __fadd_rn(1.f, m3idx::bf16_hi(gg.y));
  const float y0 = __fmul_rn(__fmul_rn(z[0], rs), w0);
  const float y1 = __fmul_rn(__fmul_rn(z[1], rs), w1);
  const float y2 = __fmul_rn(__fmul_rn(z[2], rs), w2);
  const float y3 = __fmul_rn(__fmul_rn(z[3], rs), w3);
  const uint32_t n01 = m3idx::pack_bf16x2(y0, y1), n23 = m3idx::pack_bf16x2(y2, y3);
  uint32_t amax_bf = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t b = i < 2 ? (n01 >> (16 * i)) & 0x7fffu : (n23 >> (16 * (i - 2))) & 0x7fffu;
    amax_bf = amax_bf > b ? amax_bf : b;
  }
#pragma unroll
  for (int off = 1; off < 8; off <<= 1) {
    const uint32_t other = __shfl_xor_sync(kFull, amax_bf, off);
    amax_bf = amax_bf > other ? amax_bf : other;
  }
  const int e = mx_exponent_bf16_bits(amax_bf);
  const float mul = m3idx::mx_scale_mul(e);
  const uint32_t p01 = m3idx::e4m3x2_from_f32(__fmul_rn(m3idx::bf16_lo(n01), mul),
                                              __fmul_rn(m3idx::bf16_hi(n01), mul));
  const uint32_t p23 = m3idx::e4m3x2_from_f32(__fmul_rn(m3idx::bf16_lo(n23), mul),
                                              __fmul_rn(m3idx::bf16_hi(n23), mul));
  const uint32_t word = (p01 | (p23 << 16)) & m3idx::qmx_payload_mask(e);
  *reinterpret_cast<uint32_t *>(a.img_codes + m3idxtc::unit_geom::img_code_off(tok, col, kNCap)) =
      word;
  if (qlane == 0)
    a.img_scales[m3idxtc::unit_geom::img_sf_off(tok, col, kNCap)] =
        uint8_t(m3idx::mx_scale_byte(e));
}

// One warp: groups g0 .. g0 + count - 1 of token tok (8 lanes per group, lane q of a group holds
// columns 32 g + 4 q .. + 3), coded into the token image. The carrier path loads eight steps'
// words before it codes them.
__device__ __forceinline__ void row_quant(const NormArgs &a, int tok, int g0, int count, float rs,
                                          int lane) {
  const size_t row = size_t(tok) * kH;
  const int qlane = lane & 7, q = 4 * qlane;
  const int steps = count / 4;
  if (a.lookahead != 0) {
    constexpr int kBatch = 8;
#pragma unroll 1
    for (int it0 = 0; it0 < steps; it0 += kBatch) {
      uint2 u[kBatch], gg[kBatch];
#pragma unroll
      for (int j = 0; j < kBatch; ++j)
        if (it0 + j < steps) {
          const int col = 32 * (g0 + 4 * (it0 + j) + (lane >> 3)) + q;
          u[j] = __ldcg(reinterpret_cast<const uint2 *>(a.x_idx + row + col));
          gg[j] = __ldg(reinterpret_cast<const uint2 *>(a.input_gamma + col));
        }
#pragma unroll
      for (int j = 0; j < kBatch; ++j)
        if (it0 + j < steps) {
          const int col = 32 * (g0 + 4 * (it0 + j) + (lane >> 3)) + q;
          const float z[4] = {m3idx::bf16_lo(u[j].x), m3idx::bf16_hi(u[j].x),
                              m3idx::bf16_lo(u[j].y), m3idx::bf16_hi(u[j].y)};
          quant4(a, tok, col, z, gg[j], rs, qlane);
        }
    }
    return;
  }
  for (int it = 0; it < steps; ++it) {
    const int g = g0 + 4 * it + (lane >> 3), col = 32 * g + q;
    float z[4];
    uint2 u;
    if (a.moe_ag != nullptr) {
      const uint4 h = m3ia::moe_input::hidden8(a.moe_ag, a.input_epoch, tok, col & ~7);
      u = (qlane & 1) ? make_uint2(h.z, h.w) : make_uint2(h.x, h.y);
    } else {
      u = __ldcg(reinterpret_cast<const uint2 *>(a.x + row + col));
    }
    const uint2 r = __ldcg(reinterpret_cast<const uint2 *>(a.residual + row + col));
    z[0] = __fadd_rn(m3idx::bf16_lo(u.x), m3idx::bf16_lo(r.x));
    z[1] = __fadd_rn(m3idx::bf16_hi(u.x), m3idx::bf16_hi(r.x));
    z[2] = __fadd_rn(m3idx::bf16_lo(u.y), m3idx::bf16_lo(r.y));
    z[3] = __fadd_rn(m3idx::bf16_hi(u.y), m3idx::bf16_hi(r.y));
    const uint2 gg = __ldg(reinterpret_cast<const uint2 *>(a.input_gamma + col));
    quant4(a, tok, col, z, gg, rs, qlane);
  }
}

// Shared memory of a carrier item (op scratch, inside PROJ's B-stage region [0, 67,584): the PROJ
// B filler of the CTA waits for the CTA's NORM (kNormFreeOff) before its first B stage): the four
// token rows, then the item's gamma slice; the two mbarriers above PROJ's scratch end.
constexpr uint32_t kRowBytes = uint32_t(kH) * 2u;  // one BF16 row: 14,336 B
constexpr uint32_t kNormRowsOff = 0;               // [4][kRowBytes]
constexpr uint32_t kNormGammaOff = 4u * kRowBytes; // the slice's gamma words
constexpr uint32_t kNormGammaMax = 8u * 1024u;     // staged gamma bytes at most
// The staged item's row partials: per token of the item 64 FP32 sums of squares (partial v of the
// 64-chain reduction), written by the token's two warps (each chains one 8-byte half of every
// 16-B record), read by both after a consumer barrier
constexpr uint32_t kNormPartOff = kNormGammaOff + kNormGammaMax;  // [4 tokens][64] f32
constexpr uint32_t kNormBarOff = m3idxtc::unit_geom::kScratchEnd; // the item's copies (mbarrier)
constexpr uint32_t kNormFreeOff = kNormBarOff + 8u;               // NORM's smem is released
static_assert(kNormPartOff + 4u * 64u * 4u <= kNormBarOff && kNormPartOff % 16u == 0u,
              "the row partials lie between the staged gamma words and the NORM barriers");
static_assert(kNormGammaOff + kNormGammaMax <= m3idxtc::unit_geom::kBStageEnd &&
                  kRowBytes % 16u == 0u && kNormBarOff % 8u == 0u &&
                  kNormFreeOff + 8u <= 88u * 1024u,
              "NORM staging inside PROJ's B stages, its barriers below the SCORE pipeline words");

// One thread, at the entry: the NORM barriers (the item copies' parity is the CTA's item count).
__device__ __forceinline__ void norm_init_barriers(uint8_t *dyn) {
  m3idx::mbar_init(m3idx::smem_u32(dyn + kNormBarOff), 1);
  m3idx::mbar_init(m3idx::smem_u32(dyn + kNormFreeOff), 1);
}

// All 256 consumer threads: item (request b, half h, slice s of slices); warp w handles token
// 8 b + 4 h + w % 4 and half w / 4 of the slice's groups. The carrier path stages the four rows
// (behind the tokens' stamps: lanes 0..3 of warp 0 acquire them, then fence.proxy.async.global)
// and the slice's gamma words by bulk copies into shared memory and runs the chains and the
// codes as compact loops over it (instruction fetch, not the loads, bounds a cold item); the
// arithmetic and its order are row_rs / row_quant's.
// Whether item (slice count `slices`) of a call stages its rows (the carrier path).
__host__ __device__ constexpr bool norm_staged(int lookahead, int slices) {
  return lookahead != 0 && uint32_t(kRowGroups / slices) * 64u <= kNormGammaMax;
}
// One warp (consumer warp 0) of a staged item (request b, half h, slice s): lane 0 posts the
// copies' bytes on the item barrier and copies the slice's gamma words (layer weights, no
// acquire); lanes 0..3 acquire their token's predecessor stamp (wait_residual), then
// fence.proxy.async.global, then copy the token's carrier row.
__device__ __forceinline__ void norm_item_issue(const __nv_bfloat16 *x_idx,
                                                const __nv_bfloat16 *input_gamma,
                                                const uint8_t *moe_ag, uint32_t input_epoch, int b,
                                                int h, int s, int slices, int lane, uint8_t *dyn) {
  const int tok0 = kTokensPerRequest * b + 4 * h;
  // kRowGroups / s_n by policy::norm_div_slices (no runtime division routine)
  const int count = policy::norm_div_slices(kRowGroups, slices);
  const uint32_t gbytes = uint32_t(count) * 64u;
  const uint32_t bar = m3idx::smem_u32(dyn + kNormBarOff);
  if (lane == 0) {
    m3idx::mbar_arrive_expect_tx(bar, 4u * kRowBytes + gbytes);
    m3idx::bulk_g2s(m3idx::smem_u32(dyn + kNormGammaOff), input_gamma + size_t(s) * count * 32,
                    gbytes, bar);
  }
  if (lane < 4) {
    if (moe_ag != nullptr) {
      m3ia::moe_input::wait_residual(moe_ag, tok0 + lane, input_epoch);
      asm volatile("fence.proxy.async.global;" ::: "memory");
    }
    m3idx::bulk_g2s(m3idx::smem_u32(dyn + kNormRowsOff) + uint32_t(lane) * kRowBytes,
                    x_idx + size_t(tok0 + lane) * kH, kRowBytes, bar);
  }
}

// issued: consumer warp 0 already issued the item's copies (the CTA's static item, at the entry).
// The register path of an item (no staging: lookahead == 0, or a slice whose gamma words exceed the
// stage): out of line, so the staged path and the item's ticket are one contiguous code run.
__device__ __noinline__ void norm_item_registers(const NormArgs a, int tok, int g0, int half,
                                                 int lane) {
  // every lane that reads the token's rows acquires the predecessor's NORM stamp itself
  if (a.moe_ag != nullptr)
    m3ia::moe_input::wait_residual(a.moe_ag, tok, a.input_epoch);
  const float rs = row_rs(a, tok, lane);
  row_quant(a, tok, g0, half, rs, lane);
}

// Packed FP32 pairs (PTX f32x2, sm_100+: one FMUL2 / FADD2 issue per two lanes of
// arithmetic). Each half is the IEEE single-precision operation with round-to-nearest-even and
// subnormals kept (no .ftz), exactly __fmul_rn / __fadd_rn per half; a mul and an add stay two
// instructions (no contraction), so every value is bitwise the scalar code's.
__device__ __forceinline__ float2 mul2_rn(float2 a, float2 b) {
  float2 d;
  asm("mul.rn.f32x2 %0, %1, %2;"
      : "=l"(reinterpret_cast<unsigned long long &>(d))
      : "l"(reinterpret_cast<const unsigned long long &>(a)),
        "l"(reinterpret_cast<const unsigned long long &>(b)));
  return d;
}
__device__ __forceinline__ float2 add2_rn(float2 a, float2 b) {
  float2 d;
  asm("add.rn.f32x2 %0, %1, %2;"
      : "=l"(reinterpret_cast<unsigned long long &>(d))
      : "l"(reinterpret_cast<const unsigned long long &>(a)),
        "l"(reinterpret_cast<const unsigned long long &>(b)));
  return d;
}
// The BF16 pair of a packed word as two floats (lo, hi): exact.
__device__ __forceinline__ float2 bf16x2_f2(uint32_t w) {
  return make_float2(m3idx::bf16_lo(w), m3idx::bf16_hi(w));
}
// per 16-bit half: the larger unsigned value (PTX max.u16x2)
__device__ __forceinline__ uint32_t max_u16x2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("max.u16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}

// One lane: eight consecutive columns of a staged row (16 B at row address ra) and their gamma
// words (16 B at ga): y = BF16((z rs) (1 + g)) per column, packed as quant4 packs them (n[j]: the
// columns 2 j, 2 j + 1); quant4's operations in its order (both columns of a word in one
// packed operation per step: the same per-column operations and operands).
__device__ __forceinline__ void group8_bf16(uint32_t ra, uint32_t ga, float rs, uint32_t (&n)[4]) {
  const uint4 u = m3idx::lds_128(ra), g = m3idx::lds_128(ga);
  const uint32_t uz[4] = {u.x, u.y, u.z, u.w}, ug[4] = {g.x, g.y, g.z, g.w};
  const float2 one2 = make_float2(1.f, 1.f), rs2 = make_float2(rs, rs);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 w2 = add2_rn(one2, bf16x2_f2(ug[j]));
    const float2 y2 = mul2_rn(mul2_rn(bf16x2_f2(uz[j]), rs2), w2);
    n[j] = m3idx::pack_bf16x2(y2.x, y2.y);
  }
}

// The staged item's arithmetic for warp `warp` (token tok, groups g0 .. g0 + half - 1 of slice s),
// out of line: the CTA's consumer warps 4..7 run it once dry at the entry
// (norm_item_dry) and the item's warps then run the same instruction lines warm when the rows
// land. dry: no global store, no consumer barrier (a warp barrier; each dry warp reads only the
// partial block it wrote), values unused.
// stash_s: the pass-1 values of the lane's group (four 16-B words, [step][thread]
// layout at kNormStashOff), read back by pass 2 instead of being formed again: 16 KiB of the unit
// engine's staging window [70,656, 87,040), which PROJ does not use; written and read by the same
// thread (no barrier); the item's generic stores there precede the later generic writes of the
// window (the QKFIN rows' dry call, TOPK's select words) through the item's consumer barrier
// (norm_item); no bulk copy writes the window.
constexpr uint32_t kNormStashOff = m3idxtc::unit_geom::kStagingOff; // [4][256] x 16 B
static_assert(kNormStashOff % 16u == 0u &&
                  kNormStashOff + 4u * kConsumerThreads * 16u <= m3idxtc::unit_geom::kScratchEnd,
              "the pass-1 stash lies in the staging window (free during NORM)");
__device__ __noinline__ void norm_item_staged(uint8_t *img_codes, uint8_t *img_scales, int tok,
                                              int g0, int half, int s, int count, uint32_t row_s,
                                              uint32_t gam_s, float *part_base, int warp, int lane,
                                              uint32_t stash_s, bool dry, bool skip_chain = false) {
  // The token's two warps (w and w + 4, one SM sub-partition) split its 64 x 4 chains: lane l of
  // the two warps chains the two halves of every 16-B record m = l + 32 i (columns 0..3: the chains
  // (2 l, j); columns 4..7: the chains (2 l + 1, j)); each chain adds its 28 squares in i order and
  // its partial is ((c0 + c1) + c2) + c3. The 64 partials meet in shared memory (one consumer
  // barrier), so both warps reduce the same 64 values in the same order: the same rs. Which half a
  // lane chains: hq = hh ^ bit 3 of the lane (warp w: columns 0..3 on lanes 0..7 and 16..23,
  // columns 4..7 on lanes 8..15 and 24..31; warp w + 4 the other halves). Each chain (2 lane + hq,
  // j) is one lane's 28 squares in i order and lands at part[2 lane + hq], so the 64 partials (and
  // rs) do not depend on the lane mapping; the warp's 8-B loads of a step fill the 32 banks once
  // per half warp (two wavefronts per load).
  const int hh = warp >> 2;
  const int hq = hh ^ ((lane >> 3) & 1);
  // c01 = chains (j 0, j 1), c23 = chains (j 2, j 3): two independent chains per packed add
  float2 c01 = make_float2(0.f, 0.f), c23 = make_float2(0.f, 0.f);
  // (a dry pass on warps 6..7: the chains skipped, so their warm-up starts at the code below)
  if (!skip_chain) {
#pragma unroll 2
    for (int i = 0; i < kChainSteps; ++i) {
      const uint2 u = m3idx::lds_64(row_s + uint32_t(lane + 32 * i) * 16u + 8u * uint32_t(hq));
      const float2 v01 = bf16x2_f2(u.x), v23 = bf16x2_f2(u.y);
      c01 = add2_rn(c01, mul2_rn(v01, v01));
      c23 = add2_rn(c23, mul2_rn(v23, v23));
    }
  }
  float *part = part_base + 64 * (warp & 3);
  part[2 * lane + hq] = __fadd_rn(__fadd_rn(__fadd_rn(c01.x, c01.y), c23.x), c23.y);
  // (a dry pass: warps 4..7 alone, each reading only its own partial block: a warp barrier)
  if (dry)
    __syncwarp();
  else
    m3idx::consumer_sync();
  // lane l: the partials of v = l and v = 32 + l (the torch reduce's lane pair)
  const float pv = part[lane], pw = part[32 + lane];
  const float rs =
      m3idx::gemma_rs_mean(m3idx::torch_tree_mean<kH>(__fadd_rn(pv, pw), lane), m3idx::kRmsNormEps);
  // the codes: lane l codes whole K32 groups of the warp's half, gi = l, l + 32 (half =
  // 28 groups: one trip, 56: two), so a group's amax over its 32 BF16 values is lane-local -- no
  // three-shuffle chain per four-group step (quant4: 7 or 14 dependent steps per warp; with the
  // item's code warm, those steps bound it). Pass 1 forms the group's BF16 values y = BF16((z rs)
  // w) eight columns per 16-B load and their amax, and stashes each step's four packed
  // words in shared memory (stash_s: [step][consumer thread] 16-B words, the thread's own words:
  // no barrier); pass 2 reads them back (no second pass over the staged words) and codes them with
  // the group's scale -- quant4's arithmetic per element on the same values, so the same
  // codes and scale bytes. A lane starts at chunk l / 2 (mod 4), so the 16-B loads of a quarter
  // warp (lane stride 64 B) hit distinct banks; the stash's words of a warp are consecutive. dry:
  // no global store (the stash is written and read).
#pragma unroll 1
  for (int gi = lane; gi < half; gi += 32) {
    const int col0 = 32 * (g0 + gi);
    const uint32_t rg = row_s + uint32_t(col0) * 2u;
    const uint32_t gs = gam_s + uint32_t(col0 - 32 * s * count) * 2u;
    uint32_t amax_bf = 0u;
    const uint32_t st_s = stash_s + uint32_t(32 * warp + lane) * 16u;
#pragma unroll 1
    for (int k = 0; k < 4; ++k) {
      const uint32_t off = uint32_t((k + (lane >> 1)) & 3) * 16u;
      uint32_t n[4];
      group8_bf16(rg + off, gs + off, rs, n);
      // the step's values for pass 2 (the thread's own words: no barrier)
      m3idx::sts_128(st_s + uint32_t(k) * (kConsumerThreads * 16u),
                     make_uint4(n[0], n[1], n[2], n[3]));
      // |y| bits of both halves at once (max.u16x2): the same maximum of the 32
      // values' 15-bit magnitudes as the per-half compares
#pragma unroll
      for (int i = 0; i < 4; ++i)
        amax_bf = max_u16x2(amax_bf, n[i] & 0x7fff7fffu);
    }
    amax_bf = (amax_bf & 0xffffu) > (amax_bf >> 16) ? (amax_bf & 0xffffu) : (amax_bf >> 16);
    const int e = mx_exponent_bf16_bits(amax_bf);
    const float mul = m3idx::mx_scale_mul(e);
    const float2 mul2 = make_float2(mul, mul);
    const uint32_t keep = m3idx::qmx_payload_mask(e);
#pragma unroll 1
    for (int k = 0; k < 4; ++k) {
      const int kk = (k + (lane >> 1)) & 3;
      // the step's values as pass 1 formed them (the same bits: no second
      // group8_bf16 over the staged row and gamma)
      const uint4 nv = m3idx::lds_128(st_s + uint32_t(k) * (kConsumerThreads * 16u));
      const uint32_t n[4] = {nv.x, nv.y, nv.z, nv.w};
      uint32_t w[2];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        // both columns of a word scaled in one packed multiply (the same products)
        const float2 qlo = mul2_rn(bf16x2_f2(n[2 * j]), mul2),
                     qhi = mul2_rn(bf16x2_f2(n[2 * j + 1]), mul2);
        const uint32_t plo = m3idx::e4m3x2_from_f32(qlo.x, qlo.y);
        const uint32_t phi = m3idx::e4m3x2_from_f32(qhi.x, qhi.y);
        w[j] = (plo | (phi << 16)) & keep;
      }
      if (!dry)
        *reinterpret_cast<uint2 *>(img_codes +
                                   m3idxtc::unit_geom::img_code_off(tok, col0 + 8 * kk, kNCap)) =
            make_uint2(w[0], w[1]);
    }
    if (!dry)
      img_scales[m3idxtc::unit_geom::img_sf_off(tok, col0, kNCap)] =
          uint8_t(m3idx::mx_scale_byte(e));
  }
}

// Consumer warps 4..7 at the entry (indexer_batch_body.cuh run: they take no part in the entry
// barrier of warps 0..3 and the producers): one dry pass of norm_item_staged, so its instruction
// lines are in the SM's instruction caches (and L2) when the CTA's item runs. Its operands lie in
// the unit engine's staging window of the op scratch [70,656, 87,040), which PROJ does not use; the
// window serves in turn this dry pass, the NORM items' pass-1 stash (kNormStashOff: behind the
// entry barriers, so after this pass in every warp's program order or behind the item's barriers),
// the QKFIN rows' dry call (indexer_batch_qkfin.cuh, after the NORM items' closing barrier) and
// TOPK's select words (generic stores: histograms, ids, misc words, the fine-row stage at 76 KiB,
// after many CTA barriers). This pass's bytes: one row and the gamma words (read, values discarded;
// the four dry warps read the same row) at [70,656, 85,248), the partial blocks [85,248, 86,272)
// (written by the dry warps only, each warp its own block, read back by the same warp after
// __syncwarp) and the dry stash words of lanes 0..3 of warps 4..7, up to 86,592 (they may overlap
// other dry warps' operand words: values discarded). Every writer of the window stores with generic
// stores; no bulk copy and no MMA operand covers it (TOPK's bulk copies land in [0, 64 KiB) and in
// the ring region, PROJ's B stages end at 67,584), and the proxy fence at the end of this pass is
// the writers' uniform rule; no global store, no ticket.
constexpr uint32_t kNormDryOff = m3idxtc::unit_geom::kStagingOff; // 70,656
constexpr uint32_t kNormDryGammaOff = kNormDryOff + kRowBytes;
constexpr uint32_t kNormDryPartOff = kNormDryGammaOff + 256u;
static_assert(kNormDryOff >= kNormPartOff + 4u * 64u * 4u && kNormDryOff % 16u == 0u &&
                  kNormDryPartOff + 4u * 64u * 4u <= m3idxtc::unit_geom::kScratchEnd,
              "the dry pass's operands lie in the staging window, clear of NORM's own stage");
__device__ __forceinline__ void norm_item_dry(uint8_t *dyn, int warp, int lane) {
  // half = 4: lanes 0..3 code one group each (the code loops' lines are fetched; nothing is stored
  // when dry); the gamma words read: columns 0 .. 127 (256 B). Warps 6..7 skip the chain loop
  // (skip_chain), so they fetch the code after it while warps 4..5 fetch the chains: the two halves
  // in parallel
  // the dry pass's pass-1 stash: the same window (its lanes 0..3 write words that may
  // overlap the dry row, gamma and partial words of other dry warps: values discarded either way)
  norm_item_staged(nullptr, nullptr, 0, 0, 4, 0, 1, m3idx::smem_u32(dyn + kNormDryOff),
                   m3idx::smem_u32(dyn + kNormDryGammaOff),
                   reinterpret_cast<float *>(dyn + kNormDryPartOff), warp, lane,
                   m3idx::smem_u32(dyn + kNormStashOff), true, warp >= 6);
  // the dry partial stores (generic) before any later bulk overwrite of the window (TOPK's row
  // and fine-row copies): the writing threads' own proxy fence, also in a CTA without a NORM item
  m3idx::fence_proxy_async();
}

__device__ __forceinline__ void norm_item(const NormArgs &a, int b, int h, int s, int slices,
                                          int tid, uint8_t *dyn, uint32_t &nphase, bool issued) {
  const int lane = tid & 31, warp = tid >> 5;
  static_assert(kConsumerWarps == 2 * 4 && kTokensPerRequest == policy::kNormHalves * 4,
                "two warps per token of a request half");
  const int tok0 = kTokensPerRequest * b + 4 * h, tok = tok0 + (warp & 3);
  const int count = kRowGroups / slices, half = count / policy::kNormHalves;
  const int g0 = s * count + (warp >> 2) * half;
  if (norm_staged(a.lookahead, slices)) {
    const uint32_t bar = m3idx::smem_u32(dyn + kNormBarOff);
    const uint32_t rows_s = m3idx::smem_u32(dyn + kNormRowsOff);
    const uint32_t gam_s = m3idx::smem_u32(dyn + kNormGammaOff);
    if (warp == 0 && !issued)
      norm_item_issue(a.x_idx, a.input_gamma, a.moe_ag, a.input_epoch, b, h, s, slices, lane, dyn);
    m3idx::mbar_wait(bar, nphase & 1u);
    ++nphase;
    norm_item_staged(a.img_codes, a.img_scales, tok, g0, half, s, count,
                     rows_s + uint32_t(warp & 3) * kRowBytes, gam_s,
                     reinterpret_cast<float *>(dyn + kNormPartOff), warp, lane,
                     m3idx::smem_u32(dyn + kNormStashOff), false);
  } else {
    norm_item_registers(a, tok, g0, half, lane);
  }
  // the item's generic shared-memory stores (the row partials at kNormPartOff, inside
  // PROJ's B-stage region) are ordered before the async proxy's later writes of the same bytes
  // (the B stages' bulk copies, issued behind the barrier below and the NORM-free arrival): every
  // writing thread's proxy fence before the barrier
  m3idx::fence_proxy_async();
  // the item's token-image codes and scales (generic global stores), which the PROJ units' B-stage
  // bulk copies read behind the xq ticket below: every writing thread's own
  // fence.proxy.async.global before the barrier that precedes the ticket's release (the gate's
  // fence after its acquire, indexer_batch_body.cuh, stays)
  asm volatile("fence.proxy.async.global;" ::: "memory");
  // the item's codes and scales are stored (and its staged rows read): the request's xq ticket (one
  // thread of warp 7, after the barrier, in parallel with thread 0's next claim; the PROJ producer
  // polls the ticket's count, then orders its bulk copies behind it, operand_fence); the ticket
  // keeps its count (reset at the call's exit). A reduction (no returned value: the arriving
  // thread, and with it the consumers' barrier ahead of their PROJ role, does not wait for the
  // round trip); the call's protocol word stamp_x[b], which no thread of the call reads (the PROJ
  // gate polls the ticket), is stored by the call's last CTA at its exit, beside the ticket's reset
  // (indexer_batch_body.cuh)
  m3idx::consumer_sync();
  if (tid == kConsumerThreads - 32)
    m3idx::red_release_gpu_add(a.ticket_x + b, 1u);
}

// All 256 consumer threads: the call's NORM items, item i = (request i / (2 s_n), half
// (i / s_n) % 2, slice i % s_n). CTA c starts with the static item c < U = min(kGrid, items); every
// CTA then claims items U + claim until the table is empty -- except in a call whose items fit one
// round (items <= kGrid: every call of this segment, policy::norm_slices), where every item is
// static and no claim could succeed: no claim's round trip and barrier before the CTA's NORM-free
// arrival; the claim word then stays 0 (reset at the exit).
__device__ __forceinline__ void norm_items(const NormArgs &a, const BatchShape &s, int cta, int tid,
                                           uint8_t *dyn, bool static_issued) {
  __shared__ int s_item;
  const int slices = policy::norm_slices(s.n_tokens);
  static_assert(policy::norm_slices_valid(), "every slice is whole four-group warp passes");
  const int per_req = policy::kNormHalves * slices;
  const int items = s.n_requests * per_req;
  uint32_t nphase = 0u;
  const int base = imin(kGrid, items);
  int item = cta < base ? cta : -1;
#pragma unroll 1
  for (;;) {
    if (item < 0) {
      if (items <= kGrid)
        break; // one round: every item was static (call-uniform)
      if (tid == 0)
        s_item = base + int(atomicAdd(a.claim, 1u));
      m3idx::consumer_sync();
      item = s_item;
    }
    if (item >= items)
      break;
    norm_item(a, item / per_req, (item / slices) % policy::kNormHalves, item % slices, slices, tid,
              dyn, nphase, static_issued);
    static_issued = false;
    item = -1;
  }
}

// A relaxed 16-B read at GPU scope (four words; the caller's address is 16-B aligned).
__device__ __forceinline__ uint4 ld_relaxed_gpu_v4(const uint32_t *a) {
  uint4 v;
  asm volatile("ld.relaxed.gpu.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(a)
               : "memory");
  return v;
}
// One thread (the PROJ producer's B filler, gate of pass `pass`): the token image rows of the
// pass's requests are complete; the caller's operand_fence then orders its bulk copies. The pass's
// xq tickets are polled together (relaxed loads in flight at once: four 16-B reads per poll and a
// 32-ns back-off between polls -- each poll still waits for its reads' round trip -- so the 142
// polling B lanes of a call, one per PROJ unit, load the tickets' L2 line, which the NORM items'
// arrivals update, less)
// until each holds the call's item count per request (`items` = 2 s_n: every item of the request
// arrived; the tickets count from 0 within the call and are reset only at its exit), then one
// acquire fence (the arrivals are atom.add.release.gpu, so the fence acquires every item's stores).
__device__ __forceinline__ void norm_pass_ready(const uint32_t *ticket_x, uint32_t items, int pass,
                                                int n_requests) {
  constexpr int kPassRequests = kTcPassTokens / kTokensPerRequest;
  const int b0 = pass * kPassRequests, nb = imin(n_requests, b0 + kPassRequests) - b0;
  // the pass's sixteen ticket words (64 B, 16-B aligned: the header array is line aligned and b0 a
  // multiple of 16) by four 16-B relaxed reads per poll; words of requests >= B (no item arrives on
  // them) are not tested
  static_assert(kPassRequests == 16 && priv::kHdrTicketXq % priv::kLine == 0 &&
                    (kPassRequests * 4) % 16 == 0,
                "four 16-B reads per poll: the xq tickets are line aligned, a pass's 16 B aligned");
#pragma unroll 1
  for (;;) {
    uint32_t v[kPassRequests];
#pragma unroll
    for (int q = 0; q < kPassRequests / 4; ++q) {
      const uint4 w = ld_relaxed_gpu_v4(ticket_x + b0 + 4 * q);
      v[4 * q] = w.x;
      v[4 * q + 1] = w.y;
      v[4 * q + 2] = w.z;
      v[4 * q + 3] = w.w;
    }
    bool ready = true;
#pragma unroll
    for (int i = 0; i < kPassRequests; ++i)
      ready = ready && (i >= nb || v[i] == items);
    if (ready)
      break;
    __nanosleep(32);
  }
  m3idx::fence_acquire_gpu();
}

} // namespace norm
} // namespace m3idxb
