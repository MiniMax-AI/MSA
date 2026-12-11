/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// One request count of the non-mega Attention (included by src/attention_b<N>.cu, N = 17, 18, after defining
// ATTENTION_BATCH; the device code of include_b17_18/): shared-memory setup, the launch of the call's stage-kernel chain
// and the arena layout behind a KernelInstance.
#pragma once

#include "include_b17_18/sm100/kernel/attention_stages.cuh"

namespace attention_b17_24::ATTENTION_NS {

// Allow each stage kernel's dynamic shared memory and verify that one CTA of it fits an SM; a stage whose CTAs wait on
// each other (OPROJ's split exchange) must have its whole grid co-resident.
int init(int device) {
  int previous = -1;
  cudaGetDevice(&previous);
  if (previous != device && cudaSetDevice(device) != cudaSuccess) return -1;
  int status = 0, sms = 0;
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
  for (int diag = 0; diag < 2 && status == 0; ++diag) {
    const StageLaunch *table = diag ? stage_table<true>() : stage_table<false>();
    for (int s = 0; s < kNumStages && status == 0; ++s) {
      const StageLaunch &st = table[s];
      if (cudaFuncSetAttribute(st.fn, cudaFuncAttributeMaxDynamicSharedMemorySize, int(st.smem)) != cudaSuccess) {
        status = -2;
        break;
      }
      // Every stage prefers the largest shared-memory carveout: an SM changes its L1 / shared split only when it is
      // idle, so a light stage (FIN) running at another split would keep the next heavy stage's CTAs (SCORE) off its SM
      // instead of beside it (the register caps make FIN co-resident with PROJ and with SCORE).
      if (cudaFuncSetAttribute(st.fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                               int(cudaSharedmemCarveoutMaxShared)) != cudaSuccess) {
        status = -2;
        break;
      }
      int per_sm = 0;
      if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, st.fn, st.block, st.smem) != cudaSuccess ||
          per_sm < 1 || (st.coresident && per_sm * sms < st.grid))
        status = -3;
      if (status == 0 && st.cluster > 1) {
        // A clustered stage: at least one cluster of it fits the device.
        cudaLaunchConfig_t config = {};
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeClusterDimension;
        attr[0].val.clusterDim.x = unsigned(st.cluster);
        attr[0].val.clusterDim.y = 1;
        attr[0].val.clusterDim.z = 1;
        config.gridDim = dim3(unsigned(st.grid));
        config.blockDim = dim3(unsigned(st.block));
        config.dynamicSmemBytes = st.smem;
        config.attrs = attr;
        config.numAttrs = 1;
        int clusters = 0;
        if (cudaOccupancyMaxActiveClusters(&clusters, st.fn, &config) != cudaSuccess || clusters < 1) status = -4;
      }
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
  cudaLaunchAttribute pdl[2];
  pdl[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl[0].val.programmaticStreamSerializationAllowed = 1;
  pdl[1].id = cudaLaunchAttributeClusterDimension;  // a clustered stage (OPROJ's split pairs)
  for (int s = 0; s < kNumStages; ++s) {
    cudaLaunchConfig_t config = {};
    config.gridDim = dim3(unsigned(table[s].grid));
    config.blockDim = dim3(unsigned(table[s].block));
    config.dynamicSmemBytes = table[s].smem;
    config.stream = stream;
    pdl[1].val.clusterDim.x = unsigned(table[s].cluster);
    pdl[1].val.clusterDim.y = 1;
    pdl[1].val.clusterDim.z = 1;
    config.attrs = s == 0 ? nullptr : pdl;
    config.numAttrs = s == 0 ? 0u : (table[s].cluster > 1 ? 2u : 1u);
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
      kOHalfTokens,  // OPROJ's O image boxes: token halves of 64 rows
      kTokens,       // PROJ's activation box: every token
  };
  return value;
}

}  // namespace attention_b17_24::ATTENTION_NS
