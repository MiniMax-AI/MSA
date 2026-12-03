// Host side of the die-aware NVFP4 grouped forward GEMM: tensor maps of every expert, the segments
// of the in-launch scale swizzle and the launch of the kernel variant of the format.

#include "sm100/device/nvfp4_grouped_gemm.hpp"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

#include "sm100/common/host_utils.hpp"
#include "sm100/kernel/nvfp4_grouped_gemm_kernel.cuh"

namespace minimax::training::ops::gemm::sm100 {
namespace {

using nvfp4::Geo;
using nvfp4::kNvfp4K64;
using nvfp4::kNvfp4K96;
using nvfp4::kNvfp4StaticSmemReserve;
using nvfp4::kNvfp4Threads;
using nvfp4::kSfAtomBytes;
using nvfp4::kStaging8Rows;
using nvfp4::kSwizzleChunk;
using nvfp4::kWideCtaRows;
using nvfp4::kWideUnitN;
using nvfp4::Nvfp4GroupedOperands;
using nvfp4::Nvfp4Maps;
using nvfp4::ScaleSegment;

constexpr int kScaleVector = 16; // elements of K per E4M3 scale
constexpr int kKTileElems = 256; // elements of K per k-tile
constexpr int kScaleAtoms = 4;   // scale atoms per k-tile and 128 rows

// Tensor maps of one expert. ka = atoms of the scales along K (round_up(K / 16, 4) / 4).
void fill_maps(Nvfp4Maps *mp, Nvfp4Expert const &x, int64_t K, int64_t N, bool wide) {
  uint64_t const kbytes = (uint64_t)K / 2;
  uint64_t const ka = (uint64_t)(((K / kScaleVector) + 3) / 4);
  Nvfp4Operand const &a = x.a;
  Nvfp4Operand const &b = x.b;
  {
    cuuint64_t const d[2] = {kbytes, (cuuint64_t)a.rows};
    cuuint64_t const st[1] = {(cuuint64_t)a.ld};
    cuuint32_t const bx[2] = {128, 128};
    check_tensor_map(encode_tiled(&mp->A, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, a.data, d, st, bx,
                                  CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B),
                     "NVFP4 activation");
  }
  {
    cuuint64_t const d[2] = {kbytes, (cuuint64_t)b.rows};
    cuuint64_t const st[1] = {(cuuint64_t)b.ld};
    cuuint32_t const bx[2] = {128, wide ? (cuuint32_t)kWideCtaRows : 128u};
    cuuint32_t const by[2] = {128, wide ? (cuuint32_t)(Geo<kNvfp4K96>::kNY / kCtaGroup) : 64u};
    check_tensor_map(encode_tiled(&mp->BX, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, b.data, d, st, bx,
                                  CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B),
                     "NVFP4 weight (half X)");
    check_tensor_map(encode_tiled(&mp->BY, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, b.data, d, st, by,
                                  CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B),
                     "NVFP4 weight (half Y)");
  }
  {
    uint64_t const rba = (uint64_t)((a.rows + 127) / 128);
    uint64_t const rbb = wide ? (uint64_t)Geo<kNvfp4K96>::kUnitBlocks *
                                    (uint64_t)((b.rows + kWideUnitN - 1) / kWideUnitN)
                              : (uint64_t)((b.rows + 127) / 128);
    cuuint64_t const da[3] = {128, ka, rba};
    cuuint64_t const db[3] = {128, ka, rbb};
    cuuint64_t const st[2] = {(cuuint64_t)kSfAtomBytes, (cuuint64_t)(ka * kSfAtomBytes)};
    cuuint32_t const b1[3] = {128, (cuuint32_t)kScaleAtoms, 1};
    cuuint32_t const b2[3] = {128, (cuuint32_t)kScaleAtoms, 2};
    check_tensor_map(encode_tiled(&mp->SFA, CU_TENSOR_MAP_DATA_TYPE_UINT32, 3, a.swizzled, da, st,
                                  b1, CU_TENSOR_MAP_SWIZZLE_NONE,
                                  CU_TENSOR_MAP_L2_PROMOTION_L2_256B),
                     "NVFP4 activation scales");
    check_tensor_map(encode_tiled(&mp->SFX, CU_TENSOR_MAP_DATA_TYPE_UINT32, 3, b.swizzled, db, st,
                                  b2, CU_TENSOR_MAP_SWIZZLE_NONE,
                                  CU_TENSOR_MAP_L2_PROMOTION_L2_256B),
                     "NVFP4 weight scales (half X)");
    check_tensor_map(encode_tiled(&mp->SFY, CU_TENSOR_MAP_DATA_TYPE_UINT32, 3, b.swizzled, db, st,
                                  wide ? b2 : b1, CU_TENSOR_MAP_SWIZZLE_NONE,
                                  CU_TENSOR_MAP_L2_PROMOTION_L2_256B),
                     "NVFP4 weight scales (half Y)");
  }
  {
    cuuint64_t const d[2] = {(cuuint64_t)N, (cuuint64_t)a.rows};
    cuuint64_t const st[1] = {(cuuint64_t)(x.out_ld * 2)};
    cuuint32_t const bx[2] = {64, (cuuint32_t)kStaging8Rows};
    check_tensor_map(encode_tiled(&mp->C, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.out, d, st, bx,
                                  CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE),
                     "NVFP4 output");
  }
  mp->amax_a = a.amax;
  mp->amax_b = b.amax;
  mp->rows = (int)a.rows;
  mp->c = static_cast<char *>(x.out);
  mp->c_ldb = x.out_ld * 2;
  mp->c_al32 =
      ((reinterpret_cast<uintptr_t>(x.out) & 31u) == 0 && ((x.out_ld * 2) & 31) == 0) ? 1 : 0;
  mp->m_base = 0;
}

template <int kFormat> void const *nvfp4_kernel() {
  return reinterpret_cast<void const *>(&nvfp4::nvfp4_grouped_gemm_kernel<kFormat>);
}

} // namespace

int64_t nvfp4_scale_row_blocks(int64_t rows, bool wide_weight) {
  return wide_weight ? (int64_t)Geo<kNvfp4K96>::kUnitBlocks * ((rows + kWideUnitN - 1) / kWideUnitN)
                     : (rows + 127) / 128;
}

int64_t nvfp4_swizzled_scale_bytes(int64_t rows, int64_t k, bool wide_weight) {
  int64_t const cols = k / kScaleVector;
  return std::max<int64_t>(nvfp4_scale_row_blocks(rows, wide_weight), 1) * 128 *
         ((cols + 3) / 4 * 4);
}

Nvfp4GroupedLimits nvfp4_grouped_gemm_init() {
  DeviceProperties const properties = current_device_properties();
  int const smem[2] = {nvfp4::smem_bytes<kNvfp4K64>(), nvfp4::smem_bytes<kNvfp4K96>()};
  void const *kernels[2] = {nvfp4_kernel<kNvfp4K64>(), nvfp4_kernel<kNvfp4K96>()};
  int max_clusters = 0;
  for (int i = 0; i < 2; ++i) {
    if (properties.smem_optin_bytes < smem[i] + kNvfp4StaticSmemReserve) {
      throw std::runtime_error("the device's opt-in shared memory per block (" +
                               std::to_string(properties.smem_optin_bytes) +
                               " B) is below the NVFP4 GEMM kernel's " +
                               std::to_string(smem[i] + kNvfp4StaticSmemReserve) + " B");
    }
    check_cuda(
        cudaFuncSetAttribute(kernels[i], cudaFuncAttributeMaxDynamicSharedMemorySize, smem[i]),
        "cudaFuncSetAttribute(MaxDynamicSharedMemorySize)");
    int const clusters = max_active_clusters(kernels[i], kNvfp4Threads, smem[i], properties.n_sms);
    max_clusters = (i == 0) ? clusters : std::min(max_clusters, clusters);
  }
  return Nvfp4GroupedLimits{properties.n_sms, max_clusters};
}

void launch_nvfp4_grouped_gemm(Nvfp4GroupedArgs const &args, cudaStream_t stream) {
  Nvfp4GroupedOperands ops{};
  int mt = 0;
  for (int i = 0; i < args.count; ++i) {
    Nvfp4Expert const &x = args.experts[i];
    if (x.a.rows > 0)
      fill_maps(&ops.e[i], x, args.k, args.n, args.wide);
    ops.e[i].rows = (int)x.a.rows; // an expert without rows owns no M tile; its maps are not used
    ops.e[i].m_base = x.m_base;
    mt = std::max(mt, x.m_base + (int)((x.a.rows + 255) / 256));
  }
  ops.m_owner = args.m_owner;
  // In-launch scale swizzle: segments weight e (2e) / activation e (2e + 1), row blocks of 128
  // numbered in that order; the K = 96 format (wide units) converts its B scales into the unit
  // layout.
  int64_t const cols = args.k / kScaleVector;
  int64_t rbt = 0;
  ops.rbase[0] = 0;
  for (int i = 0; i < args.count; ++i) {
    Nvfp4Expert const &x = args.experts[i];
    bool const has = x.a.rows > 0;
    int64_t const rows_b = has ? args.n : 0, rows_a = has ? x.a.rows : 0;
    ops.sw[2 * i] = ScaleSegment{static_cast<uint8_t const *>(x.b.scale),
                                 static_cast<uint32_t *>(x.b.swizzled),
                                 (int32_t)rows_b,
                                 (int32_t)cols,
                                 (int32_t)x.b.scale_ld,
                                 args.wide ? 1 : 0};
    ops.sw[2 * i + 1] = ScaleSegment{static_cast<uint8_t const *>(x.a.scale),
                                     static_cast<uint32_t *>(x.a.swizzled),
                                     (int32_t)rows_a,
                                     (int32_t)cols,
                                     (int32_t)x.a.scale_ld,
                                     0};
    ops.rbase[2 * i] = (int32_t)rbt;
    rbt += nvfp4_scale_row_blocks(rows_b, args.wide);
    ops.rbase[2 * i + 1] = (int32_t)rbt;
    rbt += nvfp4_scale_row_blocks(rows_a, false);
  }
  ops.nseg = 2 * args.count;
  ops.rbase[ops.nseg] = (int32_t)rbt;
  ops.nch = (int)((cols + kSwizzleChunk - 1) / kSwizzleChunk);
  if (rbt * ops.nch > INT32_MAX / 2)
    throw std::runtime_error("NVFP4 grouped GEMM: too many scale row blocks");
  ops.ntasks = (int)(rbt * ops.nch);
  ops.flags = reinterpret_cast<unsigned long long *>(args.flags);
  int const KT = (int)(args.k / kKTileElems);
  int const smem = args.wide ? nvfp4::smem_bytes<kNvfp4K96>() : nvfp4::smem_bytes<kNvfp4K64>();
  cudaLaunchConfig_t config = {};
  cudaLaunchAttribute attributes[2];
  fill_cluster_config(&config, attributes, args.clusters, kNvfp4Threads, smem, stream,
                      args.programmatic);
  cudaError_t status;
  if (args.wide) {
    status =
        cudaLaunchKernelEx(&config, nvfp4::nvfp4_grouped_gemm_kernel<kNvfp4K96>, ops, mt * kTileM,
                           (int)args.n, KT, args.sm_table, args.meta, args.ws, args.sms_die1);
  } else {
    status =
        cudaLaunchKernelEx(&config, nvfp4::nvfp4_grouped_gemm_kernel<kNvfp4K64>, ops, mt * kTileM,
                           (int)args.n, KT, args.sm_table, args.meta, args.ws, args.sms_die1);
  }
  check_cuda(status, "NVFP4 grouped GEMM launch");
}

} // namespace minimax::training::ops::gemm::sm100
