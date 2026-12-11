/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// The two-request instance of the non-mega Attention (included by src/attention_b2.cu after defining
// ATTENTION_BATCH): shared-memory setup, the stage-chain launch and the arena layout behind a KernelInstance.
#pragma once

#include "include/sm100_b2/kernel/attention_stages.cuh"

namespace attention_b1_2::ATTENTION_NS {

// Allow every launched stage kernel its dynamic shared memory (the TAC stage also its 16-CTA clusters) and verify
// that each can be resident (the stages do not wait on each other's CTAs: no co-residency across stages is needed).
int init(int device) {
  int previous = -1;
  cudaGetDevice(&previous);
  if (previous != device && cudaSetDevice(device) != cudaSuccess) return -1;
  int status = 0;
  for (int diag = 0; diag < 2 && status == 0; ++diag) {
    for (int i = 0; i < kLaunched && status == 0; ++i) {
      const int s = kLaunchedStages[i];
      const StageFn fn = diag ? stage_fn<true>(s) : stage_fn<false>(s);
      const void *kernel = reinterpret_cast<const void *>(fn);
      if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(stage_smem(s))) !=
          cudaSuccess) {
        status = -2;
        break;
      }
      if (s == kStAttn) {
        if (cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) != cudaSuccess) {
          status = -4;
          break;
        }
        cudaLaunchAttribute cluster[1];
        cluster[0].id = cudaLaunchAttributeClusterDimension;
        cluster[0].val.clusterDim.x = unsigned(kTacCluster);
        cluster[0].val.clusterDim.y = 1;
        cluster[0].val.clusterDim.z = 1;
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = dim3(unsigned(stage_grid(s)));
        cfg.blockDim = dim3(unsigned(stage_block(s)));
        cfg.dynamicSmemBytes = stage_smem(s);
        cfg.attrs = cluster;
        cfg.numAttrs = 1;
        int clusters = 0;
        if (cudaOccupancyMaxActiveClusters(&clusters, kernel, &cfg) != cudaSuccess || clusters < 1) status = -5;
        continue;
      }
      int per_sm = 0;
      if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, stage_block(s), stage_smem(s)) !=
              cudaSuccess ||
          per_sm < 1)
        status = -3;
    }
  }
  if (previous != device) cudaSetDevice(previous);
  return status;
}

// One call: the launched stage kernels in order on `stream` (graph capturable, no host synchronization). The first
// launches like the persistent mega kernel; every later one with programmatic stream serialization, so its
// prologue (before griddepcontrol.wait) overlaps its predecessor once every CTA of that predecessor has issued
// griddepcontrol.launch_dependents. The TAC stage launches in clusters of kTacCluster CTAs (one row each).
cudaError_t launch(const Params &params, bool diag, cudaStream_t stream) {
  Params p = params;
  for (int i = 0; i < kLaunched; ++i) {
    const int s = kLaunchedStages[i];
    p.stage = s;
    cudaLaunchAttribute attrs[2];
    unsigned n = 0;
    if (i > 0) {
      attrs[n].id = cudaLaunchAttributeProgrammaticStreamSerialization;
      attrs[n].val.programmaticStreamSerializationAllowed = 1;
      ++n;
    }
    if (s == kStAttn) {
      attrs[n].id = cudaLaunchAttributeClusterDimension;
      attrs[n].val.clusterDim.x = unsigned(kTacCluster);
      attrs[n].val.clusterDim.y = 1;
      attrs[n].val.clusterDim.z = 1;
      ++n;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(unsigned(stage_grid(s)));
    cfg.blockDim = dim3(unsigned(stage_block(s)));
    cfg.dynamicSmemBytes = stage_smem(s);
    cfg.stream = stream;
    cfg.attrs = attrs;
    cfg.numAttrs = n;
    const cudaError_t e = cudaLaunchKernelEx(&cfg, diag ? stage_fn<true>(s) : stage_fn<false>(s), p);
    if (e != cudaSuccess) return e;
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
                   arena::kOPayload, arena::kOScale, arena::kXq, arena::kXqScale, arena::kXqRec},
  };
  return value;
}

}  // namespace attention_b1_2::ATTENTION_NS
