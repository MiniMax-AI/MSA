/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// One request count of the non-mega Attention (included by src/attention_b<N>.cu after defining ATTENTION_BATCH):
// shared-memory setup, the launch of the call's stage-kernel chain and the arena layout behind a KernelInstance.
#pragma once

#include "include/sm100/kernel/attention_stages.cuh"

namespace attention_b25_32::ATTENTION_NS {

// Allow each stage kernel's dynamic shared memory and verify that one CTA of it fits an SM. (The stages have no
// cross-CTA waits: their grids need not be co-resident.) Every stage prefers the maximum shared-memory carveout: the
// SMs keep one configuration through the call (a stage's CTAs never wait for an SM to drain and reconfigure behind a
// stage of another carveout, and a light stage's CTA can share an SM with the next stage's).
int init(int device) {
  int previous = -1;
  cudaGetDevice(&previous);
  if (previous != device && cudaSetDevice(device) != cudaSuccess) return -1;
  int status = 0;
  // The ATTN stage's helpers synchronize across its CTAs (an owner acquires its helper's release): every ATTN CTA (one
  // per SM) must be resident at once.
  int sms = 0;
  if (kAttnHelp && (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess || sms < kAttnGrid))
    status = -4;
  for (int diag = 0; diag < 2 && status == 0; ++diag) {
    const StageLaunch *table = diag ? stage_table<true>() : stage_table<false>();
    for (int s = 0; s < kNumStages && status == 0; ++s) {
      const StageLaunch &st = table[s];
      if (cudaFuncSetAttribute(st.fn, cudaFuncAttributeMaxDynamicSharedMemorySize, int(st.smem)) != cudaSuccess ||
          cudaFuncSetAttribute(st.fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                               int(cudaSharedmemCarveoutMaxShared)) != cudaSuccess) {
        status = -2;
        break;
      }
      int per_sm = 0;
      if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, st.fn, st.block, st.smem) != cudaSuccess ||
          per_sm < 1)
        status = -3;
    }
  }
  if (previous != device) cudaSetDevice(previous);
  return status;
}

// The call: the stage kernels in order on one stream. The first is launched as the persistent kernel was (no launch
// attributes); every later one with programmatic stream serialization (it may start once every CTA of its
// predecessor executed griddepcontrol.launch_dependents, and waits with griddepcontrol.wait). Graph capturable.
cudaError_t launch(const Params &params, bool diag, cudaStream_t stream) {
  const StageLaunch *table = diag ? stage_table<true>() : stage_table<false>();
  void *args[1] = {const_cast<Params *>(&params)};
  cudaLaunchAttribute pdl[1];
  pdl[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl[0].val.programmaticStreamSerializationAllowed = 1;
  for (int s = 0; s < kNumStages; ++s) {
    cudaLaunchConfig_t config = {};
    config.gridDim = dim3(unsigned(table[s].grid));
    config.blockDim = dim3(unsigned(table[s].block));
    config.dynamicSmemBytes = table[s].smem;
    config.stream = stream;
    config.attrs = s == 0 ? nullptr : pdl;
    config.numAttrs = s == 0 ? 0u : 1u;
    const cudaError_t status = cudaLaunchKernelExC(&config, table[s].fn, args);
    if (status != cudaSuccess) return status;
  }
  return cudaGetLastError();
}

const KernelInstance &instance() {
  static const KernelInstance value{
      kBatch,
      init,
      launch,
      arena::kBytes,
      ArenaOffsets{arena::kScores, arena::kQ8, arena::kQi8, arena::kTopkRec, arena::kAttnO, arena::kAttnStats,
                   arena::kOPayload, arena::kOScale, arena::kXq, arena::kXqScale, arena::kXqRec, arena::kXqAtoms, arena::kScoreRec},
  };
  return value;
}

}  // namespace attention_b25_32::ATTENTION_NS
