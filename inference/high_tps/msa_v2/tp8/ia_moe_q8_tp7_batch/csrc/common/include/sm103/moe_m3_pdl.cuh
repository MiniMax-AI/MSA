#pragma once
// Launch-chain primitives of the MoE kernel (programmatic dependent launch). They live in the MoE
// namespace so that a translation unit that also includes another module's helpers of the same
// names resolves the MoE kernel's calls to these.

namespace m3moe {

// Waits until the predecessor grid has completed and its memory operations are visible.
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }

// Lets the dependent grid launch once every CTA of this grid has executed it (or exited).
__device__ __forceinline__ void pdl_launch_dependents() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// The grid wait, then the generic-to-async proxy fence: the predecessor's generic stores become
// visible to this grid's bulk copies (async proxy) as well.
__device__ __forceinline__ void fused_pred_wait() {
  pdl_wait();
  asm volatile("fence.proxy.async.global;" ::: "memory");
}

} // namespace m3moe
