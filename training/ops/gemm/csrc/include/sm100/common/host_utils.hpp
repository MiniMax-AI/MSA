#pragma once

// Host helpers shared by the launch code of the GEMM kernels: tensor-map encoding, the cluster
// launch configuration and error reporting.

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#include "sm100/common/config.hpp"

namespace minimax::training::ops::gemm::sm100 {

inline void check_cuda(cudaError_t status, char const *what) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(what) + " failed: " + cudaGetErrorString(status));
  }
}

inline void check_tensor_map(CUresult status, char const *what) {
  if (status != CUDA_SUCCESS) {
    throw std::runtime_error(std::string("cuTensorMapEncodeTiled failed for ") + what +
                             " (CUresult " + std::to_string(static_cast<int>(status)) + ")");
  }
}

// Tiled tensor map of `rank` dimensions with unit element strides and no interleave; elements
// outside the tensor are zero-filled by loads and not written by stores
// (CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE).
inline CUresult encode_tiled(CUtensorMap *tmap, CUtensorMapDataType dtype, uint32_t rank,
                             void const *ptr, cuuint64_t const *dims, cuuint64_t const *strides,
                             cuuint32_t const *box, CUtensorMapSwizzle swizzle,
                             CUtensorMapL2promotion promotion) {
  cuuint32_t const element_strides[5] = {1, 1, 1, 1, 1};
  return cuTensorMapEncodeTiled(tmap, dtype, rank, const_cast<void *>(ptr), dims, strides, box,
                                element_strides, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, promotion,
                                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

// 2-D tiled tensor map of a row-major tensor: globalDim = {dim0 = extent of the contiguous
// dimension, dim1 = rows}, the row stride in bytes, box {box0, box1}, 128-B swizzle (every box used
// here is 128 B wide in dim0). The true extents are passed, so a load zero-fills the box elements
// that lie outside the tensor, and a store or reduce-add does not write them. promotion = L2
// promotion: 256 B for the A / B operand maps of the BF16 kernel (the 128-B neighbour of every box
// row is loaded by the same or a following job), none for the C map.
inline CUresult encode_2d(CUtensorMap *tmap, CUtensorMapDataType dtype, void const *ptr,
                          uint64_t dim0, uint64_t dim1, uint64_t row_stride_bytes, uint32_t box0,
                          uint32_t box1,
                          CUtensorMapL2promotion promotion = CU_TENSOR_MAP_L2_PROMOTION_NONE) {
  cuuint64_t const dims[2] = {(cuuint64_t)dim0, (cuuint64_t)dim1};
  cuuint64_t const strides[1] = {(cuuint64_t)row_stride_bytes};
  cuuint32_t const box[2] = {(cuuint32_t)box0, (cuuint32_t)box1};
  return encode_tiled(tmap, dtype, 2, ptr, dims, strides, box, CU_TENSOR_MAP_SWIZZLE_128B,
                      promotion);
}

// 3-D view of an MN-major BF16 operand stored as [rows, cols], with cols a multiple of 64: dims
// {64, rows, cols / 64}, strides {row stride, 128 B}, box {64, 64, chunks}. One box is `chunks`
// consecutive 64-column groups of 64 rows. It lands in shared memory chunk after chunk (8192 B
// each), the same bytes as `chunks` 2-D {64, 64} boxes at consecutive 8192-B offsets. Swizzle and
// zero fill as in encode_2d, with 256-B L2 promotion.
inline CUresult encode_3d_mn(CUtensorMap *tmap, void const *ptr, uint64_t rows, uint64_t cols,
                             uint64_t row_stride_bytes, uint32_t chunks = 2) {
  cuuint64_t const dims[3] = {64, (cuuint64_t)rows, (cuuint64_t)(cols / 64)};
  cuuint64_t const strides[2] = {(cuuint64_t)row_stride_bytes, 128};
  cuuint32_t const box[3] = {64, 64, chunks};
  return encode_tiled(tmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, ptr, dims, strides, box,
                      CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
}

// Launch configuration for `clusters` 2-CTA clusters: grid (2, 1, clusters) -- one cluster per z;
// the grid extent must be a multiple of the cluster size -- `threads` per CTA, `smem_bytes` of
// dynamic shared memory, the stream and the cluster-dimension attribute (2, 1, 1). With
// `programmatic` the launch is a programmatic dependent of the preceding work on the stream (PDL).
// `attributes` must hold two entries and stay alive until the launch call has returned.
inline void fill_cluster_config(cudaLaunchConfig_t *config, cudaLaunchAttribute *attributes,
                                int clusters, int threads, int smem_bytes, cudaStream_t stream,
                                bool programmatic = false) {
  config->gridDim = dim3(kCtaGroup, 1, (unsigned)clusters);
  config->blockDim = dim3((unsigned)threads);
  config->dynamicSmemBytes = (size_t)smem_bytes;
  config->stream = stream;
  attributes[0].id = cudaLaunchAttributeClusterDimension;
  attributes[0].val.clusterDim.x = kCtaGroup;
  attributes[0].val.clusterDim.y = 1;
  attributes[0].val.clusterDim.z = 1;
  config->attrs = attributes;
  config->numAttrs = 1;
  if (programmatic) {
    attributes[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attributes[1].val.programmaticStreamSerializationAllowed = 1;
    config->numAttrs = 2;
  }
}

// Largest number of `kernel` clusters (grid of 2-CTA clusters with `threads` threads and
// `smem_bytes` of dynamic shared memory) that can be resident at once; n_sms / 2 when the query
// fails or reports 0.
inline int max_active_clusters(void const *kernel, int threads, int smem_bytes, int n_sms) {
  cudaLaunchConfig_t config = {};
  cudaLaunchAttribute attributes[2];
  fill_cluster_config(&config, attributes, 1, threads, smem_bytes, (cudaStream_t)0);
  int clusters = 0;
  cudaError_t const status = cudaOccupancyMaxActiveClusters(&clusters, kernel, &config);
  if (status != cudaSuccess || clusters <= 0) {
    (void)cudaGetLastError(); // reset the runtime's last-error state
    clusters = n_sms / kCtaGroup;
  }
  return clusters;
}

// A two-dimensional tensor view in device memory: `rows` rows of `cols` elements, the elements of a
// row contiguous, `ld` elements from the start of one row to the next.
struct MatrixView {
  void const *ptr;
  int64_t rows;
  int64_t cols;
  int64_t ld;
};

// Properties of the current device that the launch code and the host planners need.
struct DeviceProperties {
  int n_sms;
  int l2_bytes;
  int smem_optin_bytes;
};

inline DeviceProperties current_device_properties() {
  int device = -1;
  check_cuda(cudaGetDevice(&device), "cudaGetDevice");
  DeviceProperties properties{};
  check_cuda(cudaDeviceGetAttribute(&properties.n_sms, cudaDevAttrMultiProcessorCount, device),
             "cudaDeviceGetAttribute(MultiProcessorCount)");
  check_cuda(cudaDeviceGetAttribute(&properties.l2_bytes, cudaDevAttrL2CacheSize, device),
             "cudaDeviceGetAttribute(L2CacheSize)");
  check_cuda(cudaDeviceGetAttribute(&properties.smem_optin_bytes,
                                    cudaDevAttrMaxSharedMemoryPerBlockOptin, device),
             "cudaDeviceGetAttribute(MaxSharedMemoryPerBlockOptin)");
  return properties;
}

} // namespace minimax::training::ops::gemm::sm100
