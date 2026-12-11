/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// One request count of the non-mega Attention (included by src/attention_b<N>.cu after defining ATTENTION_BATCH): the
// stage kernels' attributes, the per-stage parameters, the launches and the arena layout behind a KernelInstance.
#pragma once

#include <cstring>
#include <utility>

#include "include/sm100/kernel/attention_stages.cuh"

namespace attention_b3_8::ATTENTION_NS {

using StageFn = void (*)(Params);

// The kernel of stage kind K (only the kinds of this request count's stage list are instantiated).
template <int K>
StageFn stage_fn(bool diag) {
  if constexpr (K == stage::kNorm) {
    return diag ? &k_norm<true> : &k_norm<false>;
  } else if constexpr (K == stage::kProj) {
    return diag ? &k_proj<true> : &k_proj<false>;
  } else if constexpr (K == stage::kFin) {
    return diag ? &k_fin<true> : &k_fin<false>;
  } else if constexpr (K == stage::kScore) {
    return diag ? &k_score<true> : &k_score<false>;
  } else if constexpr (K == stage::kTopk) {
    return diag ? &k_topk<true> : &k_topk<false>;
  } else if constexpr (K == stage::kAttn) {
    return diag ? &k_attn<true> : &k_attn<false>;
  } else if constexpr (K == stage::kTopkAttn) {
    if constexpr (kRowPair) {
      return diag ? &k_topk_attn_pair<true> : &k_topk_attn_pair<false>;
    } else {
      return diag ? &k_topk_attn_ra<true> : &k_topk_attn_ra<false>;
    }
  } else if constexpr (K == stage::kCombine) {
    return diag ? &k_combine<true> : &k_combine<false>;
  } else if constexpr (K == stage::kOproj) {
    return diag ? &k_oproj<true> : &k_oproj<false>;
  } else {
    static_assert(K == stage::kFinal, "a stage kind");
    return diag ? &k_final<true> : &k_final<false>;
  }
}
template <size_t... I>
void stage_fns(bool diag, StageFn *out, std::index_sequence<I...>) {
  ((out[I] = stage_fn<stage::kind(int(I))>(diag)), ...);
}

// Allow each stage kernel's dynamic shared memory and verify that its blocks (clusters) can be resident. (No stage
// spins on another block of its grid outside its cluster, so a stage needs no co-residency of its whole grid.)
int init(int device) {
  int previous = -1;
  cudaGetDevice(&previous);
  if (previous != device && cudaSetDevice(device) != cudaSuccess) return -1;
  int status = 0;
  for (int diag = 0; diag < 2 && status == 0; ++diag) {
    StageFn fns[stage::kCount];
    stage_fns(diag != 0, fns, std::make_index_sequence<stage::kCount>{});
    for (int i = 0; i < stage::kCount && status == 0; ++i) {
      const int k = stage::kind(i);
      const void *kernel = reinterpret_cast<const void *>(fns[i]);
      if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(stage::smem(k))) != cudaSuccess) {
        status = -2;
        break;
      }
      // The largest shared-memory carve-out for every stage kernel, also the small-footprint ones (NORM, FIN, COMBINE,
      // FINAL): an SM running a block with a smaller carve-out cannot host the next stage kernel's large-smem blocks
      // until it drained and was reconfigured, so the PDL prologue of PROJ (beside NORM) and OPROJ (beside COMBINE)
      // could not overlap its predecessor.
      if (cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                               int(cudaSharedmemCarveoutMaxShared)) != cudaSuccess) {
        status = -2;
        break;
      }
      int per_sm = 0;
      if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, stage::block(k), stage::smem(k)) != cudaSuccess ||
          per_sm < 1)
        status = -3;
      if (status == 0 && stage::cluster(k)) {
        cudaLaunchConfig_t config = {};
        config.gridDim = dim3(stage::grid(k));
        config.blockDim = dim3(stage::block(k));
        config.dynamicSmemBytes = stage::smem(k);
        int clusters = 0;
        if (cudaOccupancyMaxActiveClusters(&clusters, kernel, &config) != cudaSuccess || clusters < 1) status = -4;
      }
    }
  }
  if (previous != device) cudaSetDevice(previous);
  return status;
}

// Stage i's parameters: the call's, with the block -> CTA role map of its kind.
void prepare(const Params &params, Params *stage_params) {
  for (int i = 0; i < stage::kCount; ++i) {
    const int k = stage::kind(i);
    stage_params[i] = params;
    std::memset(stage_params[i].cta_map, 0, sizeof(stage_params[i].cta_map));
    for (int b = 0; b < stage::grid(k); ++b) stage_params[i].cta_map[b] = uint8_t(stage::cta(k, b));
  }
}

// The call: the first stage kernel as the persistent kernel was launched (stream order after the previous call), every
// later one with programmatic stream serialization (its blocks may start their prologue once every block of the
// predecessor has passed its griddepcontrol.launch_dependents). Graph capturable: no host synchronization, no allocation.
cudaError_t launch(const Params *stage_params, bool diag, cudaStream_t stream) {
  StageFn fns[stage::kCount];
  stage_fns(diag, fns, std::make_index_sequence<stage::kCount>{});
  cudaLaunchAttribute pdl[1];
  pdl[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl[0].val.programmaticStreamSerializationAllowed = 1;
  for (int i = 0; i < stage::kCount; ++i) {
    const int k = stage::kind(i);
    cudaLaunchConfig_t config = {};
    config.gridDim = dim3(stage::grid(k));
    config.blockDim = dim3(stage::block(k));
    config.dynamicSmemBytes = stage::smem(k);
    config.stream = stream;
    config.attrs = i == 0 ? nullptr : pdl;
    config.numAttrs = i == 0 ? 0 : 1;
    const cudaError_t status = cudaLaunchKernelEx(&config, fns[i], stage_params[i]);
    if (status != cudaSuccess) return status;
  }
  return cudaGetLastError();
}

const KernelInstance &instance() {
  static const KernelInstance value{
      kBatch,
      init,
      stage::kCount,
      prepare,
      launch,
      arena::kBytes,
      ArenaOffsets{arena::kScores, arena::kQ8, arena::kQi8, arena::kTopkRec, arena::kAttnO, arena::kAttnStats,
                   arena::kOPayload, arena::kOScale, arena::kXq, arena::kXqScale, arena::kXqRec, arena::kXqAtoms, arena::kScoreRec},
  };
  return value;
}

}  // namespace attention_b3_8::ATTENTION_NS
