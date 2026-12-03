/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// One request count of the mega kernel (included by src/mega_attention_b<N>.cu after defining
// MEGA_ATTENTION_BATCH): occupancy setup, launch and arena layout behind a KernelInstance.
#pragma once

#include "include/sm100/kernel/mega_attention_kernel.cuh"

namespace mega_attention_b3_8::MEGA_ATTENTION_NS {

// Allow the dynamic shared memory and verify that all kGrid CTAs are co-resident; the
// persistent schedule spins on cross-CTA counters and would deadlock otherwise.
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
    int sms = 0, per_sm = 0;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, kBlock, kDynamicSmemAlloc) !=
            cudaSuccess ||
        per_sm < 1 || per_sm * sms < kGrid)
      status = -3;
    // The kernel runs as clusters of two CTAs (compile-time cluster dims): every cluster
    // co-resident.
    if (status == 0) {
      cudaLaunchConfig_t config = {};
      config.gridDim = dim3(kGrid);
      config.blockDim = dim3(kBlock);
      config.dynamicSmemBytes = kDynamicSmemAlloc;
      int clusters = 0;
      if (cudaOccupancyMaxActiveClusters(&clusters, kernel, &config) != cudaSuccess ||
          2 * clusters < kGrid)
        status = -4;
    }
  }
  if (previous != device)
    cudaSetDevice(previous);
  return status;
}

cudaError_t launch(const Params &params, bool diag, cudaStream_t stream) {
  if (diag)
    mega_attention_kernel<true><<<kGrid, kBlock, kDynamicSmemAlloc, stream>>>(params);
  else
    mega_attention_kernel<false><<<kGrid, kBlock, kDynamicSmemAlloc, stream>>>(params);
  return cudaGetLastError();
}

const KernelInstance &instance() {
  static const KernelInstance value{
      kBatch,
      init,
      launch,
      arena::kBytes,
      ArenaOffsets{arena::kXq, arena::kXqAtoms, arena::kPartRec},
      kCp4MinPages,
  };
  return value;
}

} // namespace mega_attention_b3_8::MEGA_ATTENTION_NS
