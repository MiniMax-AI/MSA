#pragma once
// NORM of the rank-0 multi-request index kernel: the call's activation token image (the B operand
// of the PROJ units: codes [56 K blocks][kNCap][128 B], UE8M0 scales [28 pages][kNCap][8 B],
// indexer_batch_abi.h) from the index layer's input rows.
// Items without lookahead (first, serial, index-only calls): per request kNlItems = 2 items of four
// tokens at two warps per token (norm_item_nl), claimed by every CTA, the two-warp lookahead item's
// geometry on z = x + residual. Items with lookahead (the index layer of the split calls): per
// request kLaItems = 2 items of four tokens at two warps per token (norm_item_la) or, when 4 B <=
// kGrid, kLa4Items = 4 items of two tokens at four warps per token (norm_item_la4); the same sums,
// tree and coding (bitwise the same image).
// Rows z (as the single-request stack's index NORM in
// ia_moe_q8_tp7/csrc/include/sm103/indexer_ia_m3_proj.cuh):
//   lookahead: z = the carrier row x_idx, behind the predecessor MoE's NORM stamp of the token when
//     there is a predecessor (the carrier can be that MoE's residual row): the token's first warp
//     of the item acquires the stamp (wait_residual, every lane), its lane 0 takes
//     fence.proxy.async.global and bulk copies the row into the op scratch on the CTA's NORM row
//     mbarrier, which every thread of the item waits on before it reads the row there;
//   otherwise: z = x + residual in FP32; x from the predecessor MoE's all-gather packets
//     (moe_packet_input.cuh, the header-generation reader) or, without a predecessor, from the x
//     rows; the residual rows behind the token's NORM stamp (acquired by every reading lane).
// Arithmetic (the single-request stack's, in its order): the sum of squares in 64 x 4 chains
// (chain (v, j) adds the squares of the elements 4 v + 256 i + j, i = 0 .. 27, in i order; the
// partial of v is ((c0 + c1) + c2) + c3), the torch tree mean of the 64 partials, the Gemma
// rs = rsqrt(mean + eps); y = (z rs)(1 + gamma) rounded to BF16; per K32 group the MX exponent e of
// the BF16 amax, the E4M3 codes of y 2^-e (satfinite; 0 when e = -127) and the scale byte e + 127.
// In a two-warp item lane l of the column-half ch warp holds the chains (32 ch + l, j), j = 0 .. 3
// (columns 128 ch + 4 l + j of every 256-column stripe), added in stripe order. Readiness: each
// item adds one to its request's xq ticket (red.release, no return value awaited); the PROJ
// producer of a pass waits until the tickets of the pass's requests reach their item counts
// (kNlItems, or kLaItems / kLa4Items with lookahead: norm_pass_ready); the request's K-head QKFIN
// item resets the ticket and sets stamp_x[b] = epoch behind its pass's PROJ stamps
// (indexer_batch_qkfin.cuh qkfin_k_item).
#include <cuda_bf16.h>

#include "indexer_batch_packet.cuh"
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

// cvt.rn.bf16x2.f32 / cvt.rn.satfinite.e4m3x2.f32 as plain (non-volatile) asm: the instructions
// and rounding of m3idx::pack_bf16x2 / e4m3x2_from_f32, free to interleave across the groups of a
// row.
__device__ __forceinline__ uint32_t nq_pack_bf16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ uint32_t nq_e4m3x2(float lo, float hi) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}

// Packed FP32 pairs as plain (non-volatile) asm: mul.rn.f32x2 / add.rn.f32x2 round each element as
// the scalar mul.rn / add.rn (no .ftz: subnormals kept; never contracted into an fma), so a pair
// computed here is bitwise the two scalar results.
__device__ __forceinline__ float2 nq_mul2(float2 a, float2 b) {
  float2 d;
  asm("{\n\t.reg .b64 ra, rb, rd;\n\tmov.b64 ra, {%2, %3};\n\tmov.b64 rb, {%4, %5};\n\t"
      "mul.rn.f32x2 rd, ra, rb;\n\tmov.b64 {%0, %1}, rd;\n\t}"
      : "=f"(d.x), "=f"(d.y)
      : "f"(a.x), "f"(a.y), "f"(b.x), "f"(b.y));
  return d;
}
__device__ __forceinline__ float2 nq_add2(float2 a, float2 b) {
  float2 d;
  asm("{\n\t.reg .b64 ra, rb, rd;\n\tmov.b64 ra, {%2, %3};\n\tmov.b64 rb, {%4, %5};\n\t"
      "add.rn.f32x2 rd, ra, rb;\n\tmov.b64 {%0, %1}, rd;\n\t}"
      : "=f"(d.x), "=f"(d.y)
      : "f"(a.x), "f"(a.y), "f"(b.x), "f"(b.y));
  return d;
}
// c + v v per element (the chains' step: __fadd_rn(c, __fmul_rn(v, v)) for both elements)
__device__ __forceinline__ float2 nq_sq_acc2(float2 c, float2 v) {
  return nq_add2(c, nq_mul2(v, v));
}
// The BF16 pair of a word as two floats (element 0 in the low half).
__device__ __forceinline__ float2 nq_bf16x2_f2(uint32_t w) {
  return make_float2(m3idx::bf16_lo(w), m3idx::bf16_hi(w));
}

// The token image of a lane's quad: the code word of stripe i (columns 256 i + c0 .. + 3, c0 < 256)
// lies at img_code_off(tok, c0) + i kImgCodeStripe and the scale byte of its K32 group at
// img_sf_off(tok, c0) + i kImgSfStripe (the K-block-major codes: two K blocks per stripe, the
// swizzle depends only on the column inside the K block and on the token; the page-major scales:
// one page per stripe), so the coding loops add a stripe stride to per-lane bases.
constexpr size_t kImgCodeStripe = size_t(2) * kNCap * m3idxtc::unit_geom::kKBlock;
constexpr size_t kImgSfStripe = size_t(kNCap) * m3idxtc::unit_geom::kSfPerRow;
static_assert(m3idxtc::unit_geom::kPageK == 256 && 2 * m3idxtc::unit_geom::kKBlock == 256 &&
                  m3idxtc::unit_geom::img_code_off(7, 256 * 27 + 128 + 4 * 31, kNCap) ==
                      m3idxtc::unit_geom::img_code_off(7, 128 + 4 * 31, kNCap) +
                          27 * kImgCodeStripe &&
                  m3idxtc::unit_geom::img_code_off(500, 256 * 5 + 4 * 9, kNCap) ==
                      m3idxtc::unit_geom::img_code_off(500, 4 * 9, kNCap) + 5 * kImgCodeStripe &&
                  m3idxtc::unit_geom::img_sf_off(7, 256 * 27 + 128 + 4 * 31, kNCap) ==
                      m3idxtc::unit_geom::img_sf_off(7, 128 + 4 * 31, kNCap) + 27 * kImgSfStripe &&
                  m3idxtc::unit_geom::img_sf_off(500, 256 * 5 + 4 * 9, kNCap) ==
                      m3idxtc::unit_geom::img_sf_off(500, 4 * 9, kNCap) + 5 * kImgSfStripe,
              "per-stripe strides of the token image (codes and scales)");

// Lookahead items (request b, half hp): consumer warp w handles token 8 b + 4 hp + w / 2 and the
// column half ch = w % 2 of every 256-column stripe (lane l: columns 128 ch + 4 l .. + 3 of stripe
// i, i = 0 .. 27, i.e. chain v = 32 ch + l). The item's four rows are bulk copied into the op
// scratch (la_row_copy: the ch = 0 warp of each token); every lane reads its 28 row quads there
// (after the row mbarrier) and adds its chain (v, j) in i order, the two warps of a token exchange
// their chain partials through shared memory (the tree input of torch lane l is partial(l) +
// partial(l + 32): the two warps' lane l, in that order), both run the same tree, and each warp
// codes the 112 K32 groups of its half from the copied row (8 lanes per group, the quad layout of
// quant_quad): the arithmetic and its order of the Arithmetic paragraph above.
constexpr int kLaTokens = kConsumerWarps / 2;           // tokens of a lookahead item
constexpr int kLaItems = kTokensPerRequest / kLaTokens; // lookahead items of a request
constexpr int kLaHalfCols = 128;                        // columns of a half per stripe
// chain-partial exchange of the lookahead items: [256 consumer threads] floats in the op scratch
// above every phase's layout (PROJ, SCORE and TOPK end below it; checked in the body)
constexpr uint32_t kLaXchOff = 87040u;
constexpr uint32_t kLaXchBytes = uint32_t(kConsumerThreads) * 4u;
static_assert(kLaTokens * kLaItems == kTokensPerRequest && 2 * kLaHalfCols * 1 == 256 &&
                  kLaXchOff + kLaXchBytes <= m3ia::kOpScratchBytes,
              "lookahead NORM: two warps per token, the exchange in the op scratch");

// The lookahead items' (1 + gamma) table: kH floats in the op scratch [kG1Off, + 4 kH) (free while
// the CTA's NORM items run: the PROJ unit's B stages, which overwrite it, are issued behind the
// NORM-done barrier, and every consumer thread's proxy fence precedes that barrier's arrival).
// Built by the item's 256 threads before its exchange barrier from the input gamma (the same
// __fadd_rn(1, gamma) per column as row_quant of the whole-range root,
// csrc/idx/include/sm103/indexer_batch_norm.cuh), read by the coding loop with 16-B loads.
constexpr uint32_t kG1Off = 0u;
constexpr uint32_t kG1Bytes = uint32_t(kH) * 4u;
static_assert(kG1Off + kG1Bytes <= kLaXchOff, "the (1 + gamma) table lies below the NORM exchange");
// One item's threads: the table's gamma loads (issued early: tid's quads tid + 256 j)
constexpr int kG1Quads = kH / 4 / kConsumerThreads; // 7
static_assert(kG1Quads * kConsumerThreads * 4 == kH, "whole quads per thread");
// The lookahead items' rows: the item's x_idx token rows (kLaTokens = 4 or 2 of them), bulk copied
// into the op scratch [kLaRowsOff, + tokens kLaRowBytes) (free while the CTA's NORM items run, as
// the table), token t's by lane 0 of the token's first warp behind that warp's acquire of the
// token's NORM stamp and its fence.proxy.async.global, on the CTA's NORM row mbarrier (count
// kLaRowArrivals: one arrival with the row's bytes per token, two per token of a four-warp item;
// one phase per item), which every thread of the item waits on before it reads the rows with
// shared loads (the sum of squares and the coding loop: the same quads, the same arithmetic in the
// same order). The item's ticket barrier (norm_ticket) orders a CTA's next item after every read;
// the threads' proxy fence before the NORM-done arrival orders the reads before the PROJ B stages'
// bulk copies into these bytes.
constexpr uint32_t kLaRowBytes = uint32_t(kH) * 2u; // 14,336
constexpr uint32_t kLaRowsOff = kG1Off + kG1Bytes;
static_assert(kLaRowsOff % 16u == 0u && kLaRowBytes % 16u == 0u &&
                  kLaRowsOff + 4u * kLaRowBytes <= kLaXchOff,
              "the item's rows lie between the (1 + gamma) table and the NORM exchange");
constexpr uint32_t kLaRowArrivals = 4; // the row mbarrier's count (static_assert at its users)
// One warp of an item (all 32 lanes), token tok's row: the acquire of the token's NORM stamp
// (moe_input's wait_residual, every lane), then lane 0's proxy fence, its arrival with the row's
// bytes and the row's bulk copy into row_s on row_bar, and `extra` plain arrivals. The copy carries
// an L2 evict_first cache-hint policy: the call reads each row once (here), so its lines should not
// displace the weight pages and the token image that PROJ streams right after NORM.
// prefetch (the two-warp items: no entry prefetch of their rows, norm_prefetch_rows_l2): lane 0
// first issues a value-free L2 prefetch of the row (cp.async.bulk.prefetch.L2: no value reaches a
// register, a store or a branch; the row's data is read only by the bulk copy behind the acquire),
// so that the row's lines are on their way from HBM while the warp acquires the token's stamp.
__device__ __forceinline__ void la_row_copy(const NormArgs &a, int tok, uint32_t row_s,
                                            uint32_t row_bar, int lane, int extra,
                                            bool prefetch = false) {
  if (prefetch && lane == 0)
    m3idx::prefetch_l2_bulk(a.x_idx + size_t(tok) * kH, kLaRowBytes);
  if (a.moe_ag != nullptr) {
    m3ia::moe_input::wait_residual(a.moe_ag, tok, a.input_epoch);
    __syncwarp();
  }
  if (lane == 0) {
    asm volatile("fence.proxy.async.global;" ::: "memory");
    m3idx::mbar_arrive_expect_tx(row_bar, kLaRowBytes);
    m3idx::bulk_g2s_hint(row_s, a.x_idx + size_t(tok) * kH, kLaRowBytes, row_bar,
                         m3idx::l2_evict_first());
    for (int e = 0; e < extra; ++e)
      m3idx::mbar_arrive(row_bar);
  }
  __syncwarp();
}
__device__ __forceinline__ void g1_load(const __nv_bfloat16 *gamma, int tid,
                                        uint2 (&gq)[kG1Quads]) {
#pragma unroll
  for (int j = 0; j < kG1Quads; ++j)
    gq[j] = __ldg(reinterpret_cast<const uint2 *>(gamma) + tid + kConsumerThreads * j);
}
__device__ __forceinline__ void g1_store(uint32_t g1_s, int tid, const uint2 (&gq)[kG1Quads]) {
#pragma unroll
  for (int j = 0; j < kG1Quads; ++j) {
    const uint2 gg = gq[j];
    const float w0 = __fadd_rn(1.f, m3idx::bf16_lo(gg.x)),
                w1 = __fadd_rn(1.f, m3idx::bf16_hi(gg.x));
    const float w2 = __fadd_rn(1.f, m3idx::bf16_lo(gg.y)),
                w3 = __fadd_rn(1.f, m3idx::bf16_hi(gg.y));
    asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};" ::"r"(
                     g1_s + 16u * uint32_t(tid + kConsumerThreads * j)),
                 "f"(w0), "f"(w1), "f"(w2), "f"(w3)
                 : "memory");
  }
}
// One quad's MX coding (the whole-range root's row_quant arithmetic: y = (z rs)(1 + gamma) rounded
// to BF16, the MX exponent of the group's BF16 amax, the E4M3 codes) with the (1 + gamma) factors
// of stripe i0 + k read from the table.
template <int kL>
__device__ __forceinline__ void
quant_quad_lock_g1(uint8_t *__restrict__ code0, uint8_t *__restrict__ sf0, int i0, int c0,
                   int qlane, const uint2 (&ub)[kL], uint32_t g1_s, float rs) {
  uint32_t n01[kL], n23[kL], amax[kL];
#pragma unroll
  for (int k = 0; k < kL; ++k) {
    const uint2 zz = ub[k];
    float w0, w1, w2, w3;
    asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(w0), "=f"(w1), "=f"(w2), "=f"(w3)
                 : "r"(g1_s + 4u * uint32_t(256 * (i0 + k) + c0))
                 : "memory");
    // y = (z rs)(1 + gamma) per element, as pairs
    const float2 rs2 = make_float2(rs, rs);
    const float2 y01 = nq_mul2(nq_mul2(nq_bf16x2_f2(zz.x), rs2), make_float2(w0, w1));
    const float2 y23 = nq_mul2(nq_mul2(nq_bf16x2_f2(zz.y), rs2), make_float2(w2, w3));
    n01[k] = nq_pack_bf16x2(y01.x, y01.y);
    n23[k] = nq_pack_bf16x2(y23.x, y23.y);
    const uint32_t b0 = n01[k] & 0x7fffu, b1 = (n01[k] >> 16) & 0x7fffu;
    const uint32_t b2 = n23[k] & 0x7fffu, b3 = (n23[k] >> 16) & 0x7fffu;
    const uint32_t m01 = b0 > b1 ? b0 : b1, m23 = b2 > b3 ? b2 : b3;
    amax[k] = m01 > m23 ? m01 : m23;
  }
#pragma unroll
  for (int off = 1; off < 8; off <<= 1) {
#pragma unroll
    for (int k = 0; k < kL; ++k) {
      const uint32_t other = __shfl_xor_sync(kFull, amax[k], off);
      amax[k] = amax[k] > other ? amax[k] : other;
    }
  }
#pragma unroll
  for (int k = 0; k < kL; ++k) {
    const size_t st = size_t(i0 + k);
    const int e = mx_exponent_bf16_bits(amax[k]);
    const float mul = m3idx::mx_scale_mul(e);
    const float2 mul2 = make_float2(mul, mul);
    const float2 s01 = nq_mul2(nq_bf16x2_f2(n01[k]), mul2);
    const float2 s23 = nq_mul2(nq_bf16x2_f2(n23[k]), mul2);
    const uint32_t p01 = nq_e4m3x2(s01.x, s01.y);
    const uint32_t p23 = nq_e4m3x2(s23.x, s23.y);
    const uint32_t word = (p01 | (p23 << 16)) & m3idx::qmx_payload_mask(e);
    *reinterpret_cast<uint32_t *>(code0 + st * kImgCodeStripe) = word;
    if (qlane == 0)
      sf0[st * kImgSfStripe] = uint8_t(m3idx::mx_scale_byte(e));
  }
}

__device__ __forceinline__ void norm_item_la(const NormArgs &a, int b, int hp, uint32_t xch_s,
                                             int tid, uint32_t row_bar, uint32_t row_par) {
  const int lane = tid & 31, warp = tid >> 5;
  const int ch = warp & 1;
  const int tok = kTokensPerRequest * b + kLaTokens * hp + (warp >> 1);
  const int c0 = kLaHalfCols * ch + 4 * lane;
  // the lane's stripe-0 token image addresses in registers (the argument block lives in shared
  // memory; the coding loop's global stores would otherwise reload it): stripe i at + i stride
  uint8_t *const code0 = a.img_codes + m3idxtc::unit_geom::img_code_off(tok, c0, kNCap);
  uint8_t *const sf0 = a.img_scales + m3idxtc::unit_geom::img_sf_off(tok, c0, kNCap);
  // the item's rows into the op scratch (the first warp of each token: its acquire, lane 0 the
  // row's bulk copy; kLaTokens arrivals)
  static_assert(kLaTokens == int(kLaRowArrivals), "one row arrival per token of a two-warp item");
  const uint32_t rows_s = xch_s - kLaXchOff + kLaRowsOff;
  if (ch == 0)
    la_row_copy(a, tok, rows_s + uint32_t(warp >> 1) * kLaRowBytes, row_bar, lane, 0, true);
  // this lane's quad of stripe i at q_s + 512 i (token warp >> 1 of the item, columns c0 .. + 3)
  const uint32_t q_s = rows_s + uint32_t(warp >> 1) * kLaRowBytes + 2u * uint32_t(c0);
  float c[4] = {0.f, 0.f, 0.f, 0.f};
  uint2 gq[kG1Quads];
  {
    // the (1 + gamma) table's gamma loads in flight with the rows' copies
    g1_load(a.input_gamma, tid, gq);
    m3idx::mbar_wait(row_bar, row_par);
    // the sum of squares: the 28 quads in i order from the rows (rolled, four quads per step)
    constexpr int kSumLock = 4;
    static_assert(kChainSteps % kSumLock == 0, "whole steps of the sum");
#pragma unroll 1
    for (int i0 = 0; i0 < kChainSteps; i0 += kSumLock) {
#pragma unroll
      for (int k = 0; k < kSumLock; ++k) {
        const uint2 uq = m3idx::lds_64(q_s + 512u * uint32_t(i0 + k));
        // c_j + v_j v_j per element, as pairs
        const float2 c01 = nq_sq_acc2(make_float2(c[0], c[1]), nq_bf16x2_f2(uq.x));
        const float2 c23 = nq_sq_acc2(make_float2(c[2], c[3]), nq_bf16x2_f2(uq.y));
        c[0] = c01.x;
        c[1] = c01.y;
        c[2] = c23.x;
        c[3] = c23.y;
      }
    }
  }
  constexpr int kLock = 7;
  static_assert(kChainSteps % kLock == 0, "whole lockstep steps");
  // the table, published by the exchange barrier below
  const uint32_t g1_s = xch_s - kLaXchOff + kG1Off;
  g1_store(g1_s, tid, gq);
  // partial of chain v = 32 ch + lane
  const float pv = __fadd_rn(__fadd_rn(__fadd_rn(c[0], c[1]), c[2]), c[3]);
  m3idx::sts_u32(xch_s + 4u * uint32_t(tid), __float_as_uint(pv));
  m3idx::consumer_sync();
  const float po = m3idx::lds_f32(xch_s + 4u * uint32_t(tid ^ 32));
  const float in = ch == 0 ? __fadd_rn(pv, po) : __fadd_rn(po, pv);
  const float rs = m3idx::gemma_rs_mean(m3idx::torch_tree_mean<kH>(in, lane), m3idx::kRmsNormEps);
  // the coding loop, rolled (its code stays in the instruction cache): seven stripes in lockstep
  // (four steps of the 28 stripes: seven independent amax chains per step), the step's quads read
  // from the copied rows
#pragma unroll 1
  for (int i0 = 0; i0 < kChainSteps; i0 += kLock) {
    uint2 ua[kLock];
#pragma unroll
    for (int k = 0; k < kLock; ++k)
      ua[k] = m3idx::lds_64(q_s + 512u * uint32_t(i0 + k));
    quant_quad_lock_g1<kLock>(code0, sf0, i0, c0, lane & 7, ua, g1_s, rs);
  }
}

// All 256 consumer threads, after an item's stores: the request's xq ticket, one release
// increment by the last thread after the barrier (red.release.gpu: no return value is awaited, so
// thread 0's next claim overlaps it). The ticket is the request's token-image readiness word: the
// PROJ B-stage fillers of the request's pass poll it until it reaches the request's item count
// (norm_pass_ready) and acquire every item's stores with the final count (the increments form one
// release sequence); the request's K-head QKFIN item resets it and sets stamp_x[b] = epoch once it
// has acquired every PROJ (tile, pass) stamp of the request's pass, i.e. after every filler's
// polls (indexer_batch_qkfin.cuh qkfin_k_item).
__device__ __forceinline__ void norm_ticket(const NormArgs &a, int b, int tid) {
  m3idx::consumer_sync();
  if (tid == kConsumerThreads - 1)
    m3idx::red_release_gpu_add(a.ticket_x + b, 1u);
}

// Lookahead item at four warps per token (calls with 4 B <= kGrid: every item is the static item of
// one CTA): item (request b, quarter qp) = tokens 8 b + 2 qp + tl, tl = warp >> 2; warp sub = warp
// & 3 holds column half ch = sub & 1 and hq = sub >> 1. Sum of squares: lane l holds the chains (v
// = 32 ch + l, j = 2 hq, 2 hq + 1) (the quad's BF16 pair hq of every stripe, added in i order); the
// hq = 0 warp stores c0 + c1, the hq = 1 warp completes ((c0 + c1) + c2) + c3 = partial(v) (the
// two-warp item's order), then every warp of the token runs the torch tree on partial(l) +
// partial(l + 32) (exchange in the op scratch [kLaXchOff, + 1 KiB): c0 + c1 at [tl][v], the
// partials 512 B above). Coding: warp (ch, hq) codes the stripes 14 hq .. 14 hq + 13 of its column
// half with quant_quad_lock_g1 (the two-warp item's arithmetic per quad). The item's two rows are
// bulk copied into the op scratch (la_row_copy: the sub = 0 warp of each token), the pairs and
// quads read there after the row mbarrier. Token image bitwise equal.
constexpr int kLa4Items = 4;                   // items of a request in the four-warp form
constexpr int kLa4HalfSteps = kChainSteps / 2; // stripes coded by one warp
static_assert(kConsumerWarps == 8 && kTokensPerRequest == 2 * kLa4Items && kLa4HalfSteps == 14 &&
                  2u * 128u * 4u <= kLaXchBytes,
              "four warps per token: two tokens per item, the two exchanges in 1 KiB");
__device__ __forceinline__ void norm_item_la4(const NormArgs &a, int b, int qp, uint32_t xch_s,
                                              int tid, uint32_t row_bar, uint32_t row_par) {
  const int lane = tid & 31, warp = tid >> 5;
  const int tl = warp >> 2, sub = warp & 3, ch = sub & 1, hq = sub >> 1;
  const int tok = kTokensPerRequest * b + 2 * qp + tl;
  const int c0 = kLaHalfCols * ch + 4 * lane;
  // the lane's stripe-0 token image addresses (stripe i at + i stride)
  uint8_t *const code0 = a.img_codes + m3idxtc::unit_geom::img_code_off(tok, c0, kNCap);
  uint8_t *const sf0 = a.img_scales + m3idxtc::unit_geom::img_sf_off(tok, c0, kNCap);
  // the item's rows into the op scratch (the first warp of each token: its acquire, lane 0 the
  // row's bulk copy and one more arrival; 2 x 2 arrivals)
  static_assert(2 * 2 == int(kLaRowArrivals), "two row arrivals per token of a four-warp item");
  const uint32_t rows_s = xch_s - kLaXchOff + kLaRowsOff;
  if (sub == 0)
    la_row_copy(a, tok, rows_s + uint32_t(tl) * kLaRowBytes, row_bar, lane, 1);
  // this lane's quad of stripe i at q_s + 512 i (token tl of the item, columns c0 .. + 3); this
  // warp's pair hq of it is the quad's word hq
  const uint32_t q_s = rows_s + uint32_t(tl) * kLaRowBytes + 2u * uint32_t(c0);
  float c[2] = {0.f, 0.f};
  uint2 gq[kG1Quads];
  {
    // the (1 + gamma) table's gamma loads in flight with the rows' copies
    g1_load(a.input_gamma, tid, gq);
    m3idx::mbar_wait(row_bar, row_par);
    // the sum of squares: the 28 pairs in i order from the rows (rolled, four pairs per step)
    constexpr int kSumLock = 4;
    static_assert(kChainSteps % kSumLock == 0, "whole steps of the sum");
#pragma unroll 1
    for (int i0 = 0; i0 < kChainSteps; i0 += kSumLock) {
#pragma unroll
      for (int k = 0; k < kSumLock; ++k) {
        const uint2 uq = m3idx::lds_64(q_s + 512u * uint32_t(i0 + k));
        const uint32_t up = hq != 0 ? uq.y : uq.x;
        const float2 c01 = nq_sq_acc2(make_float2(c[0], c[1]), nq_bf16x2_f2(up));
        c[0] = c01.x;
        c[1] = c01.y;
      }
    }
  }
  constexpr int kLock = 2;
  static_assert(kLa4HalfSteps % kLock == 0, "whole lockstep steps");
  const int s0 = kLa4HalfSteps * hq;
  // the table, published by the exchange barriers below
  const uint32_t g1_s = xch_s - kLaXchOff + kG1Off;
  g1_store(g1_s, tid, gq);
  const uint32_t vslot = 4u * uint32_t(64 * tl + 32 * ch + lane);
  if (hq == 0)
    m3idx::sts_u32(xch_s + vslot, __float_as_uint(__fadd_rn(c[0], c[1])));
  m3idx::consumer_sync();
  if (hq == 1) {
    const float c01 = m3idx::lds_f32(xch_s + vslot);
    const float pv = __fadd_rn(__fadd_rn(c01, c[0]), c[1]);
    m3idx::sts_u32(xch_s + 512u + vslot, __float_as_uint(pv));
  }
  m3idx::consumer_sync();
  const float plo = m3idx::lds_f32(xch_s + 512u + 4u * uint32_t(64 * tl + lane));
  const float phi = m3idx::lds_f32(xch_s + 512u + 4u * uint32_t(64 * tl + 32 + lane));
  const float in = __fadd_rn(plo, phi);
  const float rs = m3idx::gemma_rs_mean(m3idx::torch_tree_mean<kH>(in, lane), m3idx::kRmsNormEps);
#pragma unroll 1
  for (int i0 = 0; i0 < kLa4HalfSteps; i0 += kLock) {
    uint2 ua[kLock];
#pragma unroll
    for (int k = 0; k < kLock; ++k)
      ua[k] = m3idx::lds_64(q_s + 512u * uint32_t(s0 + i0 + k));
    quant_quad_lock_g1<kLock>(code0, sf0, s0 + i0, c0, lane & 7, ua, g1_s, rs);
  }
}

// Non-lookahead items (first, serial and index-only calls): per request kNlItems = 2 items of four
// tokens at two warps per token, the two-warp lookahead item's geometry (warp w: token 8 b + 4
// hp + w / 2 and column half ch = w % 2; lane l: columns 128 ch + 4 l .. + 3 of stripe i, i.e. the
// four chains (v = 32 ch + l, j)), on the rows z = x + residual in FP32 per element: x from
// the x rows or the predecessor's all-gather packets (pkt::hidden8_rec_batch: lanes 8 k .. 8 k + 7
// read page 4 i + 2 ch + k / 2, lane l its record (l / 2) % 8, the half l % 2 of which holds its
// quad), the residual rows (with a predecessor: behind the token's NORM stamp, acquired by every
// lane). Pass 1: the stripes' x and residual quads in batches of kNlBatch stripes (every load of a
// batch in flight before the batch is used), the chains added in i order, each lane's x quads
// staged in the op scratch rows region at the lookahead item's quad addresses (lane-private: in
// pass 2 the same lane reads back its own quads, so no barrier orders them); the partials, their
// exchange and the torch tree as in norm_item_la. Pass 2: the residual quads loaded again (L2) for
// 2 kNlLock stripes at a time and the x quads from the staging, coded kNlLock stripes in lockstep
// with the (1 + gamma) table (quant_quad_lock_g1z). Per element the operations of the
// single-request stack's NORM in its order: the token image is bitwise the single-request stack's.
constexpr int kNlItems = kLaItems; // items of a request (four tokens each)
constexpr int kNlBatch = 7;        // stripes per load batch of pass 1 (the predecessor's packets)
constexpr int kNlBatchX = 14;      // stripes per load batch of the four-warp item (the x rows)
constexpr int kNlLock = 7;         // stripes per lockstep step of pass 2
static_assert(kChainSteps % kNlBatch == 0 && kChainSteps % (2 * kNlLock) == 0 &&
                  kLaRowsOff + uint32_t(kLaTokens) * kLaRowBytes <= kLaXchOff,
              "whole batches; the item's x staging is the two-warp lookahead item's rows region");

// quant_quad_lock_g1 on z = x + residual (FP32 per element, __fadd_rn): the x quads xb and the
// residual quads rb of stripes i0 .. i0 + kL - 1 (the same values, the same arithmetic afterwards).
template <int kL>
__device__ __forceinline__ void
quant_quad_lock_g1z(uint8_t *__restrict__ code0, uint8_t *__restrict__ sf0, int i0, int c0,
                    int qlane, const uint2 (&xb)[kL], const uint2 (&rb)[kL], uint32_t g1_s,
                    float rs) {
  uint32_t n01[kL], n23[kL], amax[kL];
#pragma unroll
  for (int k = 0; k < kL; ++k) {
    const uint2 xx = xb[k], rr = rb[k];
    float w0, w1, w2, w3;
    asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(w0), "=f"(w1), "=f"(w2), "=f"(w3)
                 : "r"(g1_s + 4u * uint32_t(256 * (i0 + k) + c0))
                 : "memory");
    // z = x + r and y = (z rs)(1 + gamma) per element, as pairs
    const float2 rs2 = make_float2(rs, rs);
    const float2 z01 = nq_add2(nq_bf16x2_f2(xx.x), nq_bf16x2_f2(rr.x));
    const float2 z23 = nq_add2(nq_bf16x2_f2(xx.y), nq_bf16x2_f2(rr.y));
    const float2 y01 = nq_mul2(nq_mul2(z01, rs2), make_float2(w0, w1));
    const float2 y23 = nq_mul2(nq_mul2(z23, rs2), make_float2(w2, w3));
    n01[k] = nq_pack_bf16x2(y01.x, y01.y);
    n23[k] = nq_pack_bf16x2(y23.x, y23.y);
    const uint32_t b0 = n01[k] & 0x7fffu, b1 = (n01[k] >> 16) & 0x7fffu;
    const uint32_t b2 = n23[k] & 0x7fffu, b3 = (n23[k] >> 16) & 0x7fffu;
    const uint32_t m01 = b0 > b1 ? b0 : b1, m23 = b2 > b3 ? b2 : b3;
    amax[k] = m01 > m23 ? m01 : m23;
  }
#pragma unroll
  for (int off = 1; off < 8; off <<= 1) {
#pragma unroll
    for (int k = 0; k < kL; ++k) {
      const uint32_t other = __shfl_xor_sync(kFull, amax[k], off);
      amax[k] = amax[k] > other ? amax[k] : other;
    }
  }
#pragma unroll
  for (int k = 0; k < kL; ++k) {
    const size_t st = size_t(i0 + k);
    const int e = mx_exponent_bf16_bits(amax[k]);
    const float mul = m3idx::mx_scale_mul(e);
    const float2 mul2 = make_float2(mul, mul);
    const float2 s01 = nq_mul2(nq_bf16x2_f2(n01[k]), mul2);
    const float2 s23 = nq_mul2(nq_bf16x2_f2(n23[k]), mul2);
    const uint32_t p01 = nq_e4m3x2(s01.x, s01.y);
    const uint32_t p23 = nq_e4m3x2(s23.x, s23.y);
    const uint32_t word = (p01 | (p23 << 16)) & m3idx::qmx_payload_mask(e);
    *reinterpret_cast<uint32_t *>(code0 + st * kImgCodeStripe) = word;
    if (qlane == 0)
      sf0[st * kImgSfStripe] = uint8_t(m3idx::mx_scale_byte(e));
  }
}

// All 256 consumer threads: non-lookahead item (request b, half hp).
__device__ __forceinline__ void norm_item_nl(const NormArgs &a, int b, int hp, uint32_t xch_s,
                                             int tid) {
  namespace mi = m3ia::moe_input;
  const int lane = tid & 31, warp = tid >> 5;
  const int ch = warp & 1;
  const int tok = kTokensPerRequest * b + kLaTokens * hp + (warp >> 1);
  const int c0 = kLaHalfCols * ch + 4 * lane;
  // the argument fields in registers (the argument block lives in shared memory; the staging's and
  // the coding loop's stores would otherwise reload them)
  uint8_t *const code0 = a.img_codes + m3idxtc::unit_geom::img_code_off(tok, c0, kNCap);
  uint8_t *const sf0 = a.img_scales + m3idxtc::unit_geom::img_sf_off(tok, c0, kNCap);
  const uint8_t *const moe_ag = a.moe_ag;
  const uint32_t in_ep = a.input_epoch;
  const __nv_bfloat16 *const res = a.residual + size_t(tok) * kH + c0;
  // the token's rows into L2 while its stamp is acquired (value-free prefetches by lane 0 of the
  // token's ch = 0 warp: the residual row and the x row or the token's packet range; no value
  // reaches a register, a store or a branch, the loads below follow the acquire)
  if (ch == 0 && lane == 0) {
    m3idx::prefetch_l2_bulk(a.residual + size_t(tok) * kH, kLaRowBytes);
    if (moe_ag != nullptr) {
      const size_t lo = mi::packet_record_off(in_ep, tok, 0, 0);
      const size_t hi = mi::packet_record_off(in_ep, tok, kH / 64 - 1, mi::kPageRecords) + 16;
      if (hi > lo && hi - lo <= size_t(2) * kLaRowBytes && (lo & 15u) == 0u)
        m3idx::prefetch_l2_bulk(moe_ag + lo, uint32_t(hi - lo));
    } else {
      m3idx::prefetch_l2_bulk(a.x + size_t(tok) * kH, kLaRowBytes);
    }
  }
  // the (1 + gamma) table's gamma loads in flight with the rows' loads
  uint2 gq[kG1Quads];
  g1_load(a.input_gamma, tid, gq);
  if (moe_ag != nullptr) {
    // every lane acquires the predecessor's stamp of the token itself before it reads the token's
    // rows (generic L2-coherent loads: no proxy fence needed)
    mi::wait_residual(moe_ag, tok, in_ep);
    __syncwarp();
  }
  // this lane's staged x quad of stripe i at q_s + 512 i (the lookahead item's quad address)
  const uint32_t q_s =
      xch_s - kLaXchOff + kLaRowsOff + uint32_t(warp >> 1) * kLaRowBytes + 2u * uint32_t(c0);
  float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
  for (int i0 = 0; i0 < kChainSteps; i0 += kNlBatch) {
    uint2 xb[kNlBatch], rb[kNlBatch];
#pragma unroll
    for (int k = 0; k < kNlBatch; ++k)
      rb[k] = __ldcg(reinterpret_cast<const uint2 *>(res + 256 * (i0 + k)));
    if (moe_ag != nullptr) {
      int pg[kNlBatch], rc[kNlBatch];
      uint4 h[kNlBatch];
#pragma unroll
      for (int k = 0; k < kNlBatch; ++k) {
        pg[k] = 4 * (i0 + k) + 2 * ch + (lane >> 4);
        rc[k] = (lane >> 1) & 7;
      }
      pkt::hidden8_rec_batch<kNlBatch>(moe_ag, in_ep, tok, pg, rc, h);
#pragma unroll
      for (int k = 0; k < kNlBatch; ++k)
        xb[k] = (lane & 1) ? make_uint2(h[k].z, h[k].w) : make_uint2(h[k].x, h[k].y);
    } else {
#pragma unroll
      for (int k = 0; k < kNlBatch; ++k)
        xb[k] =
            __ldcg(reinterpret_cast<const uint2 *>(a.x + size_t(tok) * kH + c0 + 256 * (i0 + k)));
    }
#pragma unroll
    for (int k = 0; k < kNlBatch; ++k) {
      m3idx::sts_64(q_s + 512u * uint32_t(i0 + k), xb[k]);
      // z = x + r, then c + z z per element, as pairs
      const float2 c01 = nq_sq_acc2(make_float2(c[0], c[1]),
                                    nq_add2(nq_bf16x2_f2(xb[k].x), nq_bf16x2_f2(rb[k].x)));
      const float2 c23 = nq_sq_acc2(make_float2(c[2], c[3]),
                                    nq_add2(nq_bf16x2_f2(xb[k].y), nq_bf16x2_f2(rb[k].y)));
      c[0] = c01.x;
      c[1] = c01.y;
      c[2] = c23.x;
      c[3] = c23.y;
    }
  }
  // the table, published by the exchange barrier below
  const uint32_t g1_s = xch_s - kLaXchOff + kG1Off;
  g1_store(g1_s, tid, gq);
  // partial of chain v = 32 ch + lane; the token's other warp (tid ^ 32) holds chain v ^ 32
  const float pv = __fadd_rn(__fadd_rn(__fadd_rn(c[0], c[1]), c[2]), c[3]);
  m3idx::sts_u32(xch_s + 4u * uint32_t(tid), __float_as_uint(pv));
  m3idx::consumer_sync();
  const float po = m3idx::lds_f32(xch_s + 4u * uint32_t(tid ^ 32));
  const float in = ch == 0 ? __fadd_rn(pv, po) : __fadd_rn(po, pv);
  const float rs = m3idx::gemma_rs_mean(m3idx::torch_tree_mean<kH>(in, lane), m3idx::kRmsNormEps);
  // the coding loop, rolled: the residual quads of 2 kNlLock stripes in flight, then two lockstep
  // steps of kNlLock stripes on the staged x quads
#pragma unroll 1
  for (int i0 = 0; i0 < kChainSteps; i0 += 2 * kNlLock) {
    uint2 rb[2 * kNlLock];
#pragma unroll
    for (int k = 0; k < 2 * kNlLock; ++k)
      rb[k] = __ldcg(reinterpret_cast<const uint2 *>(res + 256 * (i0 + k)));
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      uint2 xb[kNlLock], rr[kNlLock];
#pragma unroll
      for (int k = 0; k < kNlLock; ++k) {
        xb[k] = m3idx::lds_64(q_s + 512u * uint32_t(i0 + kNlLock * hh + k));
        rr[k] = rb[kNlLock * hh + k];
      }
      quant_quad_lock_g1z<kNlLock>(code0, sf0, i0 + kNlLock * hh, c0, lane & 7, xb, rr, g1_s, rs);
    }
  }
}

// Non-lookahead item at four warps per token (calls with 4 B <= kGrid, as the lookahead forms'
// norm_item_la4): item (request b, quarter qp) = tokens 8 b + 2 qp + tl, tl = warp >> 2; warp
// sub = warp & 3 holds column half ch = sub & 1 and hq = sub >> 1: lane l loads the pair hq of
// its quad (columns 128 ch + 4 l + 2 hq, + 1 of each stripe) of x and of the residual, stages both
// pairs in the op scratch rows region (token tl's x row at row 2 tl, its residual row at row
// 2 tl + 1, the lookahead item's quad addresses) and adds the squares of z = x + r to the chains
// (v = 32 ch + l, j = 2 hq, 2 hq + 1) in i order; the exchange and the tree of norm_item_la4 (the
// hq = 0 warp's c0 + c1, then ((c0 + c1) + c2) + c3); warp (ch, hq) codes the stripes
// 14 hq .. 14 hq + 13 of its column half from the staged x and residual quads (the exchange
// barriers order every lane's staging stores before them). Token image bitwise equal.
constexpr int kNl4Items = kLa4Items; // items of a request in the four-warp form (two tokens each)
static_assert(kLaRowsOff + 4u * kLaRowBytes <= kLaXchOff,
              "the four-warp item's x and residual rows of two tokens below the NORM exchange");
// Pass 1 of a four-warp item, kN stripes i0 .. of one lane (its x and residual pairs loaded): in i
// order both pairs staged at xs_s / rs_s + 512 i, z = x + r per element, the squares added.
template <int kN>
__device__ __forceinline__ void nl4_sum_stage(const uint32_t (&xb)[kN], const uint32_t (&rb)[kN],
                                              uint32_t xs_s, uint32_t rs_s, int i0, float (&c)[2]) {
#pragma unroll
  for (int k = 0; k < kN; ++k) {
    m3idx::sts_u32(xs_s + 512u * uint32_t(i0 + k), xb[k]);
    m3idx::sts_u32(rs_s + 512u * uint32_t(i0 + k), rb[k]);
    const float2 c01 =
        nq_sq_acc2(make_float2(c[0], c[1]), nq_add2(nq_bf16x2_f2(xb[k]), nq_bf16x2_f2(rb[k])));
    c[0] = c01.x;
    c[1] = c01.y;
  }
}
// All 256 consumer threads: four-warp non-lookahead item (request b, quarter qp).
__device__ __forceinline__ void norm_item_nl4(const NormArgs &a, int b, int qp, uint32_t xch_s,
                                              int tid) {
  namespace mi = m3ia::moe_input;
  const int lane = tid & 31, warp = tid >> 5;
  const int tl = warp >> 2, sub = warp & 3, ch = sub & 1, hq = sub >> 1;
  const int tok = kTokensPerRequest * b + 2 * qp + tl;
  const int c0 = kLaHalfCols * ch + 4 * lane;
  uint8_t *const code0 = a.img_codes + m3idxtc::unit_geom::img_code_off(tok, c0, kNCap);
  uint8_t *const sf0 = a.img_scales + m3idxtc::unit_geom::img_sf_off(tok, c0, kNCap);
  const uint8_t *const moe_ag = a.moe_ag;
  const uint32_t in_ep = a.input_epoch;
  const __nv_bfloat16 *const res = a.residual + size_t(tok) * kH + c0 + 2 * hq;
  // the token's rows into L2 while its stamp is acquired (value-free, lane 0 of the token's
  // sub = 0 warp; as norm_item_nl)
  if (sub == 0 && lane == 0) {
    m3idx::prefetch_l2_bulk(a.residual + size_t(tok) * kH, kLaRowBytes);
    if (moe_ag != nullptr) {
      const size_t lo = mi::packet_record_off(in_ep, tok, 0, 0);
      const size_t hi = mi::packet_record_off(in_ep, tok, kH / 64 - 1, mi::kPageRecords) + 16;
      if (hi > lo && hi - lo <= size_t(2) * kLaRowBytes && (lo & 15u) == 0u)
        m3idx::prefetch_l2_bulk(moe_ag + lo, uint32_t(hi - lo));
    } else {
      m3idx::prefetch_l2_bulk(a.x + size_t(tok) * kH, kLaRowBytes);
    }
  }
  uint2 gq[kG1Quads];
  g1_load(a.input_gamma, tid, gq);
  if (moe_ag != nullptr) {
    mi::wait_residual(moe_ag, tok, in_ep);
    __syncwarp();
  }
  // this lane's quads of stripe i: x at xq_s + 512 i, residual at rq_s + 512 i; its pair hq at + 4
  // hq
  const uint32_t rows_s = xch_s - kLaXchOff + kLaRowsOff;
  const uint32_t xq_s = rows_s + uint32_t(2 * tl) * kLaRowBytes + 2u * uint32_t(c0);
  const uint32_t rq_s = xq_s + kLaRowBytes;
  float c[2] = {0.f, 0.f};
  if (moe_ag != nullptr) {
#pragma unroll 1
    for (int i0 = 0; i0 < kChainSteps; i0 += kNlBatch) {
      uint32_t xb[kNlBatch], rb[kNlBatch];
#pragma unroll
      for (int k = 0; k < kNlBatch; ++k)
        rb[k] = __ldcg(reinterpret_cast<const uint32_t *>(res + 256 * (i0 + k)));
      int pg[kNlBatch], rc[kNlBatch];
      uint4 h[kNlBatch];
#pragma unroll
      for (int k = 0; k < kNlBatch; ++k) {
        pg[k] = 4 * (i0 + k) + 2 * ch + (lane >> 4);
        rc[k] = (lane >> 1) & 7;
      }
      pkt::hidden8_rec_batch<kNlBatch>(moe_ag, in_ep, tok, pg, rc, h);
      // the record's word 2 (l % 2) + hq: columns 8 (l / 2) + 4 (l % 2) + 2 hq, + 1 of the record
#pragma unroll
      for (int k = 0; k < kNlBatch; ++k) {
        const uint32_t w01 = hq != 0 ? h[k].y : h[k].x, w23 = hq != 0 ? h[k].w : h[k].z;
        xb[k] = (lane & 1) ? w23 : w01;
      }
      nl4_sum_stage<kNlBatch>(xb, rb, xq_s + 4u * uint32_t(hq), rq_s + 4u * uint32_t(hq), i0, c);
    }
  } else {
    const __nv_bfloat16 *const xr = a.x + size_t(tok) * kH + c0 + 2 * hq;
#pragma unroll 1
    for (int i0 = 0; i0 < kChainSteps; i0 += kNlBatchX) {
      uint32_t xb[kNlBatchX], rb[kNlBatchX];
#pragma unroll
      for (int k = 0; k < kNlBatchX; ++k)
        rb[k] = __ldcg(reinterpret_cast<const uint32_t *>(res + 256 * (i0 + k)));
#pragma unroll
      for (int k = 0; k < kNlBatchX; ++k)
        xb[k] = __ldcg(reinterpret_cast<const uint32_t *>(xr + 256 * (i0 + k)));
      nl4_sum_stage<kNlBatchX>(xb, rb, xq_s + 4u * uint32_t(hq), rq_s + 4u * uint32_t(hq), i0, c);
    }
  }
  // the table, published by the exchange barriers below (as the staging stores)
  const uint32_t g1_s = xch_s - kLaXchOff + kG1Off;
  g1_store(g1_s, tid, gq);
  const uint32_t vslot = 4u * uint32_t(64 * tl + 32 * ch + lane);
  if (hq == 0)
    m3idx::sts_u32(xch_s + vslot, __float_as_uint(__fadd_rn(c[0], c[1])));
  m3idx::consumer_sync();
  if (hq == 1) {
    const float c01 = m3idx::lds_f32(xch_s + vslot);
    const float pv = __fadd_rn(__fadd_rn(c01, c[0]), c[1]);
    m3idx::sts_u32(xch_s + 512u + vslot, __float_as_uint(pv));
  }
  m3idx::consumer_sync();
  const float plo = m3idx::lds_f32(xch_s + 512u + 4u * uint32_t(64 * tl + lane));
  const float phi = m3idx::lds_f32(xch_s + 512u + 4u * uint32_t(64 * tl + 32 + lane));
  const float in = __fadd_rn(plo, phi);
  const float rs = m3idx::gemma_rs_mean(m3idx::torch_tree_mean<kH>(in, lane), m3idx::kRmsNormEps);
  // the coding loop: stripes 14 hq .. 14 hq + 13, kNlLock at a time, x and residual quads staged
  const int s0 = kLa4HalfSteps * hq;
  static_assert(kLa4HalfSteps % kNlLock == 0, "whole lockstep steps of a four-warp item");
#pragma unroll 1
  for (int i0 = 0; i0 < kLa4HalfSteps; i0 += kNlLock) {
    uint2 xb[kNlLock], rb[kNlLock];
#pragma unroll
    for (int k = 0; k < kNlLock; ++k) {
      xb[k] = m3idx::lds_64(xq_s + 512u * uint32_t(s0 + i0 + k));
      rb[k] = m3idx::lds_64(rq_s + 512u * uint32_t(s0 + i0 + k));
    }
    quant_quad_lock_g1z<kNlLock>(code0, sf0, s0 + i0, c0, lane & 7, xb, rb, g1_s, rs);
  }
}

// All 256 consumer threads: the call's non-lookahead items, item i = (request i / kNlItems, half
// i % kNlItems), every item claimed (one atomicAdd of thread 0 on the call's NORM claim word, from
// 0: the claim set is reset by the call's last CTA, cta_exit) until the table is empty: no item is
// bound to a CTA, so the CTAs that are resident first take the items (the serial form's CTAs start
// as the predecessor's CTAs leave) and the CTAs without an item are not a fixed set. A function of
// its own (not inlined), so that the split form's lookahead items and the code after them are
// contiguous in the kernel's instruction stream (fetched cold at the call's start); the layout is
// that of the CUDA 13.4 toolchain, and a rename or compiler change needs a performance re-check.
// The unnamed int (the caller's CTA) keeps that symbol and its calling sequence.
__device__ __noinline__ void norm_items_nl(const NormArgs &a, const BatchShape &s, int,
                                           uint32_t xch_s, int tid) {
  __shared__ int s_item_nl;
  // four warps per token (kNl4Items per request) when every such item has a CTA of its own
  const int per = kNl4Items * s.n_requests <= kGrid ? kNl4Items : kNlItems;
  const int items = per * s.n_requests;
#pragma unroll 1
  for (;;) {
    if (tid == 0)
      s_item_nl = int(atomicAdd(a.claim, 1u));
    m3idx::consumer_sync();
    const int item = s_item_nl;
    if (item >= items)
      break;
    if (per == kNl4Items)
      norm_item_nl4(a, item / per, item % per, xch_s, tid);
    else
      norm_item_nl(a, item / per, item % per, xch_s, tid);
    // (its consumer barrier orders every thread's reads of the exchange, the table, the staging
    // and s_item_nl before the next item's stores)
    norm_ticket(a, item / per, tid);
  }
}

// One thread at the CTA's entry (the request table's N and B, a valid shape): value-free L2
// prefetches (cp.async.bulk.prefetch.L2, no value is read) of the x_idx rows of the CTA's static
// lookahead NORM item (norm_items' item wi = (cta - free0) mod kGrid: request wi / per, tokens
// kTokensPerRequest / per of part wi % per, per = kLa4Items when 4 B <= kGrid, else kLaItems; the
// kernel entry calls it for the four-warp form only), and on CTA 0 of the input gamma. The item's
// row copies (la_row_copy) are issued only after the token's first warp acquires the token's NORM
// stamp (wait_residual) and lane 0's fence.proxy.async.global; the prefetch only lets those copies
// find the lines in L2.
__device__ __forceinline__ void norm_prefetch_rows_l2(const __nv_bfloat16 *x_idx,
                                                      const __nv_bfloat16 *gamma, int n_tokens,
                                                      int n_requests, int cta) {
  const int free0 = proj_call_units(n_tokens);
  const int per = kLa4Items * n_requests <= kGrid ? kLa4Items : kLaItems;
  const int items = per * n_requests;
  const int wi = (cta + kGrid - free0) % kGrid;
  if (wi < imin(kGrid, items)) {
    const int b = wi / per, tpi = kTokensPerRequest / per, t0 = tpi * (wi % per);
#pragma unroll 1
    for (int t = 0; t < tpi; ++t)
      m3idx::prefetch_l2_bulk(x_idx + size_t(kTokensPerRequest * b + t0 + t) * kH,
                              uint32_t(kH * sizeof(__nv_bfloat16)));
  }
  if (cta == 0 && gamma != nullptr)
    m3idx::prefetch_l2_bulk(gamma, uint32_t(kH * sizeof(__nv_bfloat16)));
}
static_assert((kH * sizeof(__nv_bfloat16)) % 16 == 0 && kLaTokens * kLaItems == kTokensPerRequest &&
                  2 * kLa4Items == kTokensPerRequest,
              "whole 16-B rows; the items' token counts");

__device__ __forceinline__ void norm_items(const NormArgs &a, const BatchShape &s, int cta,
                                           int free0, uint32_t xch_s, int tid, uint32_t row_bar) {
  __shared__ int s_item;
  uint32_t row_par = 0u; // the row mbarrier's phase of the CTA's next lookahead item
  if (a.lookahead != 0) {
    // lookahead: kLaItems items per request (item i = (request i / 2, half i % 2)), or kLa4Items
    // quarter items at four warps per token when every such item has its own CTA (4 B <= kGrid);
    // worker wi = (cta - free0) mod kGrid (the CTAs without a PROJ unit first) starts with the
    // static item wi; the CTAs claim items U + claim only when the call has more items than CTAs
    const int per = kLa4Items * s.n_requests <= kGrid ? kLa4Items : kLaItems;
    const int items = per * s.n_requests;
    const int base = imin(kGrid, items);
    const int wi = (cta + kGrid - free0) % kGrid;
    int item = wi < base ? wi : -1;
#pragma unroll 1
    for (;;) {
      if (item < 0) {
        if (items <= kGrid)
          break;
        if (tid == 0)
          s_item = base + int(atomicAdd(a.claim, 1u));
        m3idx::consumer_sync();
        item = s_item;
      }
      if (item >= items)
        break;
      if (per == kLa4Items)
        norm_item_la4(a, item / per, item % per, xch_s, tid, row_bar, row_par);
      else
        norm_item_la(a, item / per, item % per, xch_s, tid, row_bar, row_par);
      row_par ^= 1u;
      norm_ticket(a, item / per, tid);
      item = -1;
    }
  } else {
    norm_items_nl(a, s, cta, xch_s, tid);
  }
  // the items' generic shared-memory accesses (the (1 + gamma) table, the non-lookahead items' x
  // staging, the exchange) precede the PROJ unit's B-stage bulk copies into the same bytes (issued
  // behind the NORM-done barrier, which the caller arrives on after this)
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  m3idx::consumer_sync();
}

// The items of a request in the call's NORM form: kLa4Items / kLaItems (lookahead, by 4 B <=
// kGrid), else kNlItems; the xq ticket's final count.
__host__ __device__ constexpr int norm_items_per_request(bool lookahead, int n_requests) {
  return lookahead ? (kLa4Items * n_requests <= kGrid ? kLa4Items : kLaItems)
                   : (kNl4Items * n_requests <= kGrid ? kNl4Items : kNlItems);
}

// One thread (the PROJ producer's B filler, gate of pass `pass`): the token image rows of the
// pass's requests are complete; the caller's operand_fence then orders its bulk copies.
// The pass's xq tickets are polled together (independent relaxed loads, one round trip; only the
// tickets not yet at their item count are polled again), then one acquire fence orders the
// caller's operand reads behind every item's release increment (one release sequence per ticket).
__device__ __forceinline__ void norm_pass_ready(const uint32_t *ticket_x, uint32_t items, int pass,
                                                int n_requests) {
  constexpr int kPassRequests = kTcPassTokens / kTokensPerRequest;
  // the tickets as 16-B relaxed loads from the pass's first request rounded down to four (ticket_x
  // is line-aligned, kMaxB entries): kVec loads cover the pass at any alignment, and the last
  // loaded entry (the pass's last request rounded up to 4 k + 3) stays below kMaxB
  constexpr int kVec = kPassRequests / 4 + 1;
  static_assert(kPassRequests + 3 <= 32 && kMaxB % 4 == 0, "one bit per entry of the loads");
  // the pass's requests (balanced passes, pass_requests(B) <= kPassRequests per pass)
  const int rp = pass_requests(n_requests);
  const int b0 = pass * rp, n = imin(n_requests, b0 + rp) - b0;
  const int a0 = b0 & ~3;
  uint32_t todo = (n > 0 ? (1u << n) - 1u : 0u) << (b0 - a0);
#pragma unroll 1
  while (todo != 0u) {
    uint4 v[kVec];
#pragma unroll
    for (int j = 0; j < kVec; ++j) {
      v[j] = make_uint4(items, items, items, items);
      if (((todo >> (4 * j)) & 0xfu) != 0u)
        asm volatile("ld.relaxed.gpu.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v[j].x), "=r"(v[j].y), "=r"(v[j].z), "=r"(v[j].w)
                     : "l"(ticket_x + a0 + 4 * j)
                     : "memory");
    }
#pragma unroll
    for (int j = 0; j < kVec; ++j) {
      const uint32_t seen = uint32_t(v[j].x == items) | (uint32_t(v[j].y == items) << 1) |
                            (uint32_t(v[j].z == items) << 2) | (uint32_t(v[j].w == items) << 3);
      todo &= ~(seen << (4 * j));
    }
    if (todo != 0u)
      __nanosleep(32);
  }
  m3idx::fence_acquire_gpu();
}

} // namespace norm
} // namespace m3idxb
