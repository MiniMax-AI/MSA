/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// The two-request instance of the mega kernel (included by src/mega_attention_b2.cu after defining
// MEGA_ATTENTION_BATCH): occupancy setup, launch and arena layout behind a KernelInstance.
//
// One and two requests compile separate header sets (include/sm100 and include/sm100_b2; both share
// include/sm100/common/params.cuh) because their schedules differ beyond the request count. Two
// requests run the splits of both requests at once, each on half of the consumer warps with S^T
// and PV on the tensor core, merge both requests in one COMBINE pass, run OPROJ on the tensor core
// and publish through this extension's multi-token mailbox; their 16-token images take a 64 KB
// scratch and leave five ring slots. One request runs a split on all consumer warps, OPROJ as
// warp-level GEMVs and publishes through the one-request mailbox shared with MegaAttention, with
// six ring slots and a 33 KB scratch.
#pragma once

#include "include/sm100_b2/kernel/mega_attention_kernel.cuh"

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
      false, // the history pages of both requests together (config.cuh cp4_mode)
  };
  return value;
}

} // namespace mega_attention_b1_2::MEGA_ATTENTION_NS
