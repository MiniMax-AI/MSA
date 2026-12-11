/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// One request count of the non-mega Attention, 13..16 requests (included by src/attention_b<N>.cu after defining
// ATTENTION_BATCH): the seven stage kernels' attributes, the call's launch chain (programmatic dependent launch:
// every stage after the first may start its predecessor-independent prologue while the previous one runs) and the arena
// layout behind a KernelInstance.
#pragma once

#include "include/sm100/kernel/attention_stages.cuh"

namespace attention_b13_16::ATTENTION_NS {

using Kernel = void (*)(Params);

// One stage kernel of the call.
struct StageLaunch {
  Kernel kernel;
  int grid, block;
  uint32_t smem;
  bool cluster;  // 2-CTA clusters (the OPROJ split exchange: DSMEM)
  bool pdl;      // programmatic stream serialization (every stage after the first)
};

// (TOPK runs inside the ATTN stage: the row's selection is made and consumed by the row's own CTA.)
constexpr int kStages = 7;
template <bool kDiag>
inline void stages(StageLaunch (&s)[kStages]) {
  s[0] = {stage_norm<kDiag>, stage::kNormGrid, kWorkerThreads, 0u, false, false};
  s[1] = {stage_proj<kDiag>, stage::kProjGrid, kBlock, stage::kProjSmem, false, true};
  s[2] = {stage_fin<kDiag>, stage::kFinGrid, stage::kFinThreads, 0u, false, true};
  s[3] = {stage_score<kDiag>, stage::kScoreGrid, stage::kScoreThreads, stage::kScoreSmem, false, true};
  s[4] = {stage_attn<kDiag>, stage::kRowGrid, kBlock, stage::kAttnSmem, false, true};
  s[5] = {stage_oproj<kDiag>, stage::kOprojGrid, kBlock, stage::kOprojSmem, true, true};
  s[6] = {stage_final<kDiag>, stage::kFinalGrid, oproj::kFinalThreads, stage::kFinalSmem, false, true};
}

inline cudaLaunchConfig_t launch_config(const StageLaunch &st, cudaStream_t stream, cudaLaunchAttribute *attr) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(st.grid, 1, 1);
  cfg.blockDim = dim3(st.block, 1, 1);
  cfg.dynamicSmemBytes = st.smem;
  cfg.stream = stream;
  int n = 0;
  if (st.cluster) {
    attr[n].id = cudaLaunchAttributeClusterDimension;
    attr[n].val.clusterDim.x = 2;
    attr[n].val.clusterDim.y = 1;
    attr[n].val.clusterDim.z = 1;
    ++n;
  }
  if (st.pdl) {
    attr[n].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[n].val.programmaticStreamSerializationAllowed = 1;
    ++n;
  }
  cfg.attrs = attr;
  cfg.numAttrs = n;
  return cfg;
}

// Allow every stage's dynamic shared memory and verify that each stage kernel fits an SM (and its clusters a GPC pair).
// No stage needs its whole grid co-resident: no stage waits on another CTA except its cluster peer (DSMEM) and FINAL's
// mailbox poll of the other ranks.
int init(int device) {
  int previous = -1;
  cudaGetDevice(&previous);
  if (previous != device && cudaSetDevice(device) != cudaSuccess) return -1;
  int status = 0;
  for (int diag = 0; diag < 2 && status == 0; ++diag) {
    StageLaunch s[kStages];
    if (diag)
      stages<true>(s);
    else
      stages<false>(s);
    for (int k = 0; k < kStages && status == 0; ++k) {
      const void *kernel = reinterpret_cast<const void *>(s[k].kernel);
      if (s[k].smem > 48u * 1024u &&
          cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(s[k].smem)) != cudaSuccess) {
        status = -2;
        break;
      }
      // Every stage prefers the largest shared-memory carveout: an SM keeps one carveout while CTAs are resident, so a
      // stage with little shared memory (NORM, FIN, FINAL) must not leave its SMs configured below the next stage's
      // footprint (the PROJ CTAs beside NORM's, the SCORE CTAs beside FIN's: they become resident at once and run their
      // predecessor-independent prologues before their wait).
      if (cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                               int(cudaSharedmemCarveoutMaxShared)) != cudaSuccess) {
        status = -2;
        break;
      }
      int per_sm = 0, clusters = 0;
      if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, s[k].block, s[k].smem) != cudaSuccess ||
          per_sm < 1) {
        status = -3;
        break;
      }
      if (s[k].cluster) {
        cudaLaunchAttribute attr[2];
        const cudaLaunchConfig_t cfg = launch_config(s[k], nullptr, attr);
        if (cudaOccupancyMaxActiveClusters(&clusters, kernel, &cfg) != cudaSuccess || clusters < 1) status = -3;
      }
    }
  }
  if (previous != device) cudaSetDevice(previous);
  return status;
}

// The call: the seven stage kernels in order on the stream (graph-capturable; no host synchronization).
cudaError_t launch(const Params &params, bool diag, cudaStream_t stream) {
  StageLaunch s[kStages];
  if (diag)
    stages<true>(s);
  else
    stages<false>(s);
  for (int k = 0; k < kStages; ++k) {
    cudaLaunchAttribute attr[2];
    const cudaLaunchConfig_t cfg = launch_config(s[k], stream, attr);
    const cudaError_t status = cudaLaunchKernelEx(&cfg, s[k].kernel, params);
    if (status != cudaSuccess) return status;
  }
  return cudaSuccess;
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

}  // namespace attention_b13_16::ATTENTION_NS
