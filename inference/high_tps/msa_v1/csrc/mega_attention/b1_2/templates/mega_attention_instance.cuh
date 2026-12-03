/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// The one-request instance of the mega kernel (included by src/mega_attention_b1.cu after defining
// MEGA_ATTENTION_BATCH): occupancy setup, launch and arena layout behind a KernelInstance. Two
// requests compile the header set of mega_attention_instance_b2.cuh (see there).
#pragma once

#include "include/sm100/kernel/mega_attention_kernel.cuh"

namespace mega_attention_b1_2::MEGA_ATTENTION_NS {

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
      kBatch, init, launch, arena::kBytes, kCp4MinPages,
      true, // one request per call: its own history pages
  };
  return value;
}

} // namespace mega_attention_b1_2::MEGA_ATTENTION_NS
