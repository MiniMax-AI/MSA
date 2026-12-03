/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// One request count of the mega kernel (included by src/mega_attention_b<N>.cu after defining
// MEGA_ATTENTION_BATCH): occupancy setup, launch and arena layout behind a KernelInstance.
#pragma once

#include "include/sm100/kernel/mega_attention_kernel.cuh"

namespace mega_attention_b9_12::MEGA_ATTENTION_NS {

// The launch: kGrid CTAs in clusters of two (CTAs 2 t, 2 t + 1: the two K splits of OPROJ tile t).
constexpr int kCluster = 2;
static_assert(kGrid % kCluster == 0, "whole clusters");
inline cudaLaunchConfig_t launch_config(cudaStream_t stream, cudaLaunchAttribute *attr) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(kGrid, 1, 1);
  cfg.blockDim = dim3(kBlock, 1, 1);
  cfg.dynamicSmemBytes = kDynamicSmemAlloc;
  cfg.stream = stream;
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = kCluster;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  return cfg;
}

// Allow the dynamic shared memory and verify that all kGrid CTAs (kGrid / 2 clusters) are
// co-resident; the persistent schedule spins on cross-CTA counters and would deadlock otherwise.
int init(int device) {
  int previous = -1;
  cudaGetDevice(&previous);
  if (previous != device && cudaSetDevice(device) != cudaSuccess)
    return -1;
  int status = 0;
  for (int diag = 0; diag < 2 && status == 0; ++diag) {
    const void *kernel = diag ? reinterpret_cast<const void *>(mega_attention_kernel<true>)
                              : reinterpret_cast<const void *>(mega_attention_kernel<false>);
    if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             int(kDynamicSmemAlloc)) != cudaSuccess) {
      status = -2;
      break;
    }
    int sms = 0, per_sm = 0, clusters = 0;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
    cudaLaunchAttribute attr[1];
    const cudaLaunchConfig_t cfg = launch_config(nullptr, attr);
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, kBlock, kDynamicSmemAlloc) !=
            cudaSuccess ||
        per_sm < 1 || per_sm * sms < kGrid ||
        cudaOccupancyMaxActiveClusters(&clusters, kernel, &cfg) != cudaSuccess ||
        clusters < kGrid / kCluster)
      status = -3;
  }
  if (previous != device)
    cudaSetDevice(previous);
  return status;
}

cudaError_t launch(const Params &params, bool diag, cudaStream_t stream) {
  cudaLaunchAttribute attr[1];
  const cudaLaunchConfig_t cfg = launch_config(stream, attr);
  if (diag)
    return cudaLaunchKernelEx(&cfg, mega_attention_kernel<true>, params);
  return cudaLaunchKernelEx(&cfg, mega_attention_kernel<false>, params);
}

const KernelInstance &instance() {
  static const KernelInstance value{
      kBatch,
      init,
      launch,
      arena::kBytes,
      ArenaOffsets{arena::kXq},
      kOGroupTokens,
      kCp4Enabled,
      kCp4Enabled ? kCp4MinPages : 0,
  };
  return value;
}

} // namespace mega_attention_b9_12::MEGA_ATTENTION_NS
