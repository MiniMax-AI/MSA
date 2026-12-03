// Host side of the die-aware NVFP4 expert dgrad: the dequantization of the experts' weights into
// the BF16 workspace and one launch of the BF16 kernel for the dgrads of all experts of a group.
//
// Die split (die information, k_in a multiple of 1024, n_out a multiple of 64, the workspace on
// die-placed memory):
//   * the workspace is cut into slots of one k-tile (64 weight rows) x one N half (k_in / 2
//     columns), at byte offset s * 64 * k_in; the caller reports the die of every slot (the die
//     that holds the majority of its bytes);
//   * N half h of every expert is stored in slots on die h (as far as die h has slots; the rest in
//     the other die's spare slots), and every slot is written by SMs of the die that holds it
//     (nvfp4_slot_dequant_kernel);
//   * the kernel (kSlotOperands) gives die h the N units of half h of every expert
//     (kMetaDie1NOffset): die h reads every B k-tile, 2/3 of the bytes of a 256 x 512 unit, from
//     its own memory; both dies read the dY rows of all M tiles. The two lists have the same
//     length.
// M split (otherwise): one dequantization launch for all experts (the experts in reverse order, so
// that the first expert of the GEMM is dequantized last), then the grouped GEMM with the host plan
// (M tiles by die of the dY or dX rows). Numerics per element: the exact dequantization of
// nvfp4_dequant.cuh, then the dgrad of the kernel (fp32 accumulation over the k-tiles of an output
// element, one BF16 rounding). Both paths use the same weights bitwise; the order of the fp32
// additions follows each path's plan.

#include "sm100/device/nvfp4_expert_dgrad.hpp"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "sm100/common/bf16_gemm_config.hpp"
#include "sm100/common/host_utils.hpp"
#include "sm100/device/bf16_gemm.hpp"
#include "sm100/kernel/bf16_gemm_kernel.cuh"
#include "sm100/kernel/nvfp4_dequant_kernel.cuh"

namespace minimax::training::ops::gemm::sm100 {
namespace {

// ceil(2^64 / d) as (low, high) words, d >= 2
void div_magic_words(uint64_t d, uint32_t *lo, uint32_t *hi) {
  const uint64_t m = ~0ull / d + 1;
  *lo = uint32_t(m);
  *hi = uint32_t(m >> 32);
}

// The dequantization record of an expert weight with its BF16 output at `out`.
DequantExpert dequant_expert(Nvfp4WeightView const &w, __nv_bfloat16 *out) {
  DequantExpert v{};
  v.packed = static_cast<const uint8_t *>(w.packed);
  v.scales = static_cast<const uint8_t *>(w.scales);
  v.amax = w.amax;
  v.out = out;
  v.ldp = w.packed_ld;
  v.lds = w.scales_ld;
  v.row_scaled = w.row_scaled ? 1 : 0;
  v.factor = 1.0f / (6.0f * float(w.e4m3_max)); // fp32: 6 * E4M3_MAX is exact, one rounded division
  return v;
}

// Dequantization of `count` experts of K = n_out rows and N = k_in columns into their workspace
// slices.
void launch_dequant(DequantExpert const *experts, int count, int64_t K, int64_t N,
                    cudaStream_t stream) {
  DequantParams p{};
  p.count = count;
  p.K = int(K);
  p.N = int(N);
  p.vec = 1;
  div_magic_words(uint64_t(N / 8), &p.mlo, &p.mhi);
  for (int i = 0; i < count; ++i) {
    DequantExpert const &v = experts[i];
    if ((reinterpret_cast<uintptr_t>(v.packed) & 3) || (v.ldp & 3))
      p.vec = 0;
    p.e[i] = v;
  }
  int64_t const chunks = K * (N / 8);
  int64_t const per_block = int64_t(kDequantThreads) * kDequantUnroll;
  dim3 const grid(unsigned((chunks + per_block - 1) / per_block), unsigned(count));
  nvfp4_dequant_kernel<<<grid, kDequantThreads, 0, stream>>>(p);
  check_cuda(cudaGetLastError(), "NVFP4 weight dequantization launch");
}

template <bool kKSplitCells, int kOperands> void const *grouped_kernel() {
  return reinterpret_cast<void const *>(&bf16_gemm_kernel<kDgrad, kKSplitCells, kOperands>);
}

// Slot table from the slot dies: N half h of chunk i (= expert * kt + k-tile) goes to the i-th slot
// of die h while die h has slots, and otherwise to the spare slots of the other die after that
// die's own ncs chunks (nslots = 2 ncs, so the spares of one die are exactly the overflow of the
// other). Every slot is used once. Returns the number of die-0 slots.
int slot_table(int8_t const *die, int nslots, int ncs, int16_t *tab) {
  std::vector<int16_t> lst[2];
  lst[0].reserve(size_t(nslots));
  lst[1].reserve(size_t(nslots));
  for (int s = 0; s < nslots; ++s)
    lst[die[s] ? 1 : 0].push_back(int16_t(s));
  for (int h = 0; h < 2; ++h) {
    const int own = int(lst[h].size());
    for (int i = 0; i < ncs; ++i)
      tab[h * ncs + i] = (i < own) ? lst[h][size_t(i)] : lst[1 - h][size_t(ncs + (i - own))];
  }
  return int(lst[0].size());
}

// Plan header of a die-split launch. Each die's list holds all mt M tiles (identity list) x the nch
// N units of its N half; die 1's units are offset by kMetaDie1NOffset = nch. Raster, L2 policies,
// tail and pacing follow the dgrad rules of the host planner (gemm_sm100.py, with its tuning
// constants) applied to these lists, except that the tail uses N pieces only (no K-split cells, so
// no scratch buffer). Returns the number of items.
int slots_header(int32_t *hdr, int mt, int nch, int kt, int pairs, int n_sms, int64_t l2_bytes,
                 int clc) {
  // the tuning constants of the host planner (gemm_sm100.py)
  constexpr int kGroupM = 8, kGroupMWide = 12;
  constexpr double kL2Budget = 0.36, kPanelHeadroom = 1.06, kNGroupGain = 0.9;
  std::memset(hdr, 0, 32 * sizeof(int32_t));
  const double k_bytes = double(kt) * kTileK * 2; // bytes of one row of a 64-element-wide k list
  const double budget = kL2Budget * double(l2_bytes);
  int grp = (kGroupMWide * kTileM * k_bytes <= budget) ? kGroupMWide : kGroupM;
  int a_res = (grp == kGroupMWide) ? 1 : 0;
  if (!a_res && grp * kTileM * k_bytes <= budget)
    a_res = 1; // the narrow group's A panels fit
  if (a_res) {
    const int gmax = int(budget / (kTileM * k_bytes * kPanelHeadroom));
    if (gmax > kGroupMWide && mt > 0) {
      const int ngroups = (mt + gmax - 1) / gmax;
      grp = std::max(kGroupMWide, (mt + ngroups - 1) / ngroups);
    }
  }
  int b_ef = a_res, ngrp = 0, a_ef = 0, b_el = 0;
  if (a_res) {
    // The planner's panels: an A panel is kTileM = 256 rows and a B panel one N unit, kUnitN = 512
    // columns, of the k list; the B panels of an N group stay resident in the L2 of the die that
    // owns the slots.
    const double a_pan = kTileM * k_bytes, b_pan = kUnitN * k_bytes;
    int h = int(budget / (b_pan * kPanelHeadroom));
    if (mt > 0 && nch > 1 && h >= 2) {
      const double m_bytes = mt * a_pan + double((mt + grp - 1) / grp) * nch * b_pan;
      const int ng = (nch + h - 1) / h;
      h = (nch + ng - 1) / ng;
      const double n_bytes = ng * double(mt) * a_pan + nch * b_pan;
      // N-grouped raster: die h keeps its own N group's B panels (die-h slots) resident in its L2
      // (evict-last). A keeps the normal L2 policy, not the planner's evict-first: in the die split
      // both dies read every A panel (each computes its N half of every M tile), so a panel has to
      // stay in its home L2 until the other die's clusters have read it as well.
      if (n_bytes < kNGroupGain * m_bytes) {
        ngrp = h;
        a_ef = 0;
        b_el = 1;
        a_res = 0;
        b_ef = 0;
      }
    }
  }
  const int units = 2 * mt * nch;
  const int r = units % pairs;
  int split = 2, ns = 0;
  if (r > 0 && 4 * r <= pairs) {
    split = 4;
    ns = r / 2 + 1;
  } // N quarters of about the last wave
  else if (2 * r <= pairs)
    ns = (2 * (r + 2) <= pairs) ? r + 2 : r;
  hdr[kMetaIdentityM] = 1;
  hdr[kMetaIdentityK] = 1;
  hdr[kMetaNumNUnits] = nch;
  hdr[kMetaMGroup] = grp;
  hdr[kMetaTailUnits0] = ns;
  hdr[kMetaTailUnits1] = ns;
  hdr[kMetaBEvictFirst] = b_ef;
  hdr[kMetaAEvictLast] = a_res;
  hdr[kMetaNumSms] = n_sms;
  hdr[kMetaCEvictFirst] = 1;
  hdr[kMetaMCount0] = mt;
  hdr[kMetaMCount1] = mt;
  hdr[kMetaMOffset0] = kMetaLists;
  hdr[kMetaMOffset1] = kMetaLists;
  hdr[kMetaKCount0] = kt;
  hdr[kMetaKCount1] = kt;
  hdr[kMetaKOffset0] = kMetaLists;
  hdr[kMetaKOffset1] = kMetaLists;
  hdr[kMetaSplit] = split;
  hdr[kMetaPace] = 1;
  hdr[kMetaNGroup] = ngrp;
  hdr[kMetaAEvictFirst] = a_ef;
  hdr[kMetaBEvictLast] = b_el;
  hdr[kMetaClusterLaunchControl] = clc;
  hdr[kMetaDie1NOffset] = nch;
  const int per_die = mt * nch + (split - 1) * std::min(mt * nch, ns);
  return 2 * per_die;
}

// Slot view {64 columns, 64 rows, N / 128 blocks of 64 columns, slots} of the weight buffer with
// boxes of `blocks` blocks of one slot; 128-B swizzle and 256-B L2 promotion as the experts' B
// maps.
CUresult encode_slots(CUtensorMap *tmap, const void *wq, uint64_t N, uint64_t nslots,
                      uint32_t blocks) {
  cuuint64_t dims[4] = {64, 64, (cuuint64_t)(N / 128), (cuuint64_t)nslots};
  cuuint64_t strides[3] = {(cuuint64_t)N, 128,
                           (cuuint64_t)(64 * N)}; // bytes: row of a slot, block, slot
  cuuint32_t box[4] = {64, 64, blocks, 1};
  cuuint32_t es[4] = {1, 1, 1, 1};
  return cuTensorMapEncodeTiled(tmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 4, const_cast<void *>(wq),
                                dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

// The die-split call: the die-local dequantization into the slots and the die-split grouped GEMM.
// `gops` holds the experts' operands (A and C maps, rows, first M tiles) and m_tiles their M tiles.
// Returns false when the plan exceeds the kernel's item limit (nothing launched).
bool launch_die_split(Nvfp4ExpertDgradArgs const &args, DequantExpert const *dq,
                      GroupedOperands const &gops, int m_tiles, cudaStream_t stream) {
  int64_t const K = args.n_out, N = args.k_in;
  int const cnt = args.count;
  int const kt = int(K / 64), ncs = cnt * kt, nslots = 2 * ncs;
  SlotOperands sops{};
  static_cast<GroupedOperands &>(sops) = gops;
  int const n0 =
      slot_table(args.slot_die, nslots, ncs, sops.tab); // slots on die 0; the others are on die 1
  sops.kt = kt;
  sops.ncs = ncs;
  int const maxc = args.max_clusters;
  int const items = slots_header(sops.hdr, m_tiles, int(N / 1024), kt, maxc, args.n_sms,
                                 int64_t(args.l2_bytes), 1);
  if (items < 1 || items > kMaxItemsPerLaunch)
    return false;
  check_tensor_map(encode_slots(&sops.Bs1, args.wq, uint64_t(N), uint64_t(nslots), 1),
                   "weight slots (1 block)");
  check_tensor_map(encode_slots(&sops.Bs2, args.wq, uint64_t(N), uint64_t(nslots), 2),
                   "weight slots (2 blocks)");
  check_tensor_map(encode_slots(&sops.Bs4, args.wq, uint64_t(N), uint64_t(nslots), 4),
                   "weight slots (4 blocks)");

  // die-local dequantization into the slots
  bool any_rowsc = false;
  int vec = 1;
  for (int i = 0; i < cnt; ++i) {
    any_rowsc = any_rowsc || dq[i].row_scaled != 0;
    if ((reinterpret_cast<uintptr_t>(dq[i].packed) & 3) || (dq[i].ldp & 3))
      vec = 0;
  }
  static_assert(kDequantTaskChunks == 2048, "a slot of 4 N chunks is N / 512 tasks");
  int const own[2] = {n0, nslots - n0};
  int64_t const tps = N / 512;
  int64_t ntask[2], na[2];
  for (int dd = 0; dd < 2; ++dd) {
    na[dd] = std::min(own[dd], ncs);
    ntask[dd] = (na[dd] + std::max(0, ncs - own[1 - dd])) * tps;
  }
  SlotDequantParams p{};
  for (int i = 0; i < cnt; ++i)
    p.e[i] = dq[i];
  p.kt = kt;
  p.ncs = ncs;
  p.vec = vec;
  for (int dd = 0; dd < 2; ++dd) {
    p.na[dd] = int(na[dd]);
    p.ntask[dd] = int(ntask[dd]);
  }
  p.tps = int(tps);
  p.half_n = int(N / 2);
  p.cps = uint32_t(N / 16);
  div_magic_words(uint64_t(N / 16), &p.mlo, &p.mhi);
  p.wq = args.wq;
  p.ctr = args.ws + kWsDequant0;
  p.sm_die = args.sm_table;
  std::memcpy(p.tab, sops.tab, sizeof(int16_t) * size_t(nslots));
  unsigned const grid = unsigned(ntask[0] + ntask[1]); // one block per task
  if (any_rowsc) {
    nvfp4_slot_dequant_kernel<true><<<grid, kDequantThreads, 0, stream>>>(p);
  } else {
    nvfp4_slot_dequant_kernel<false><<<grid, kDequantThreads, 0, stream>>>(p);
  }
  check_cuda(cudaGetLastError(), "NVFP4 slot dequantization launch");

  // The die-split GEMM: one cluster per item plus the resident clusters (cluster launch control).
  // The plan header travels in the operands, so meta is not read; the plan has no K-split cells, so
  // the scratch buffer is not used. mode3d = kMode3dB | kMode3dB4: the B boxes are 3-D-view boxes
  // and remapped units are loaded with one 4-block box.
  int const clusters = std::min(kMaxClcClusters, items + maxc);
  cudaLaunchConfig_t config = {};
  cudaLaunchAttribute attributes[2];
  fill_cluster_config(&config, attributes, clusters, kThreads, kBf16GemmSmemBytes, stream);
  check_cuda(cudaLaunchKernelEx(&config, bf16_gemm_kernel<kDgrad, false, kSlotOperands>, sops,
                                m_tiles * kTileM, int(N), int(K), args.sm_table,
                                (const int32_t *)nullptr, args.ws, args.sms_die1,
                                kMode3dB | kMode3dB4, (int32_t *)nullptr),
             "NVFP4 expert dgrad (die split) launch");
  return true;
}

} // namespace

Nvfp4ExpertDgradLimits nvfp4_expert_dgrad_init() {
  Bf16GemmLimits const dense = bf16_gemm_init();
  void const *kernels[3] = {grouped_kernel<false, kGroupedOperands>(),
                            grouped_kernel<true, kGroupedOperands>(),
                            grouped_kernel<false, kSlotOperands>()};
  int limit = dense.max_clusters;
  for (void const *kernel : kernels) {
    check_cuda(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    kBf16GemmSmemBytes),
               "cudaFuncSetAttribute(MaxDynamicSharedMemorySize)");
    limit = std::min(limit, max_active_clusters(kernel, kThreads, kBf16GemmSmemBytes, dense.n_sms));
  }
  for (int rs = 0; rs < 2; ++rs) {
    int blocks = 0;
    check_cuda(rs ? cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                        &blocks, nvfp4_slot_dequant_kernel<true>, kDequantThreads, 0)
                  : cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                        &blocks, nvfp4_slot_dequant_kernel<false>, kDequantThreads, 0),
               "cudaOccupancyMaxActiveBlocksPerMultiprocessor");
    if (blocks < 1)
      throw std::runtime_error("the NVFP4 slot dequantization kernel cannot be resident");
  }
  return Nvfp4ExpertDgradLimits{dense.n_sms, limit, dense.l2_bytes};
}

bool launch_nvfp4_expert_dgrad(Nvfp4ExpertDgradArgs const &args, cudaStream_t stream) {
  int const cnt = args.count;
  int64_t const K = args.n_out, N = args.k_in;
  // operands and tensor maps of every expert, before anything is launched (GEMM terms: K = n_out, N
  // = k_in)
  DequantExpert dq[kGroupMax];
  GroupedOperands ops{};
  for (int i = 0; i < kGroupMax; ++i)
    ops.experts[i].m_base = INT32_MAX; // unused experts own no M tile (item_operands)
  int m_base = 0, m3d = -1;
  CUtensorMapL2promotion const promo = CU_TENSOR_MAP_L2_PROMOTION_L2_256B;
  for (int i = 0; i < cnt; ++i) {
    dq[i] = dequant_expert(args.weights[i], args.wq + int64_t(i) * K * N);
    MatrixView const &dy = args.dy[i];
    MatrixView const &out = args.out[i];
    int64_t const M = dy.rows;
    GroupExpert &e = ops.experts[i];
    e.rows = int(M);
    e.m_base = m_base;
    m_base += int((M + 255) / 256);
    // the maps of the dense dgrad: A = dY, B = the expert's BF16 weight [K, N] in the workspace, C
    // = dX
    void const *bptr = dq[i].out;
    check_tensor_map(
        encode_2d(&e.A, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, dy.ptr, K, M, dy.ld * 2, 64, 128, promo),
        "dY");
    int mode3d = 0;
    if (N % 64 == 0 && encode_3d_mn(&e.B, bptr, K, N, N * 2) == CUDA_SUCCESS) {
      mode3d |= kMode3dB;
      check_tensor_map(
          encode_2d(&e.Bq, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, bptr, N, K, N * 2, 64, 64, promo),
          "weight quarter view");
    } else {
      check_tensor_map(
          encode_2d(&e.B, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, bptr, N, K, N * 2, 64, 64, promo),
          "weight");
      e.Bq = e.B;
    }
    e.B4 = e.B;
    if ((mode3d & kMode3dB) && N >= 256 &&
        encode_3d_mn(&e.B4, bptr, K, N, N * 2, 4) == CUDA_SUCCESS)
      mode3d |= kMode3dB4;
    if (m3d < 0) {
      m3d = mode3d;
    } else if (m3d != mode3d) {
      throw std::runtime_error("the experts of a launch must share one tensor-map layout");
    }
    check_tensor_map(
        encode_2d(&e.C, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, out.ptr, N, M, out.ld * 2, 64, 64), "dX");
  }
  ops.m_owner = args.m_owner;

  if (args.slot_die != nullptr)
    return launch_die_split(args, dq, ops, m_base, stream);

  // M split: dequantization, then the grouped GEMM on the same stream
  launch_dequant(dq, cnt, K, N, stream);
  cudaLaunchConfig_t config = {};
  cudaLaunchAttribute attributes[2];
  fill_cluster_config(&config, attributes, args.clusters, kThreads, kBf16GemmSmemBytes, stream);
  int const M = m_base * kTileM;
  cudaError_t status;
  if (args.scratch != nullptr) {
    status = cudaLaunchKernelEx(&config, bf16_gemm_kernel<kDgrad, true, kGroupedOperands>, ops, M,
                                int(N), int(K), args.sm_table, args.meta, args.ws, args.sms_die1,
                                m3d, args.scratch);
  } else {
    status = cudaLaunchKernelEx(&config, bf16_gemm_kernel<kDgrad, false, kGroupedOperands>, ops, M,
                                int(N), int(K), args.sm_table, args.meta, args.ws, args.sms_die1,
                                m3d, args.scratch);
  }
  check_cuda(status, "NVFP4 expert dgrad (M split) launch");
  return true;
}

} // namespace minimax::training::ops::gemm::sm100
