#pragma once
#include "include/sm100/collective/expert_body.cuh"
namespace moe_b1::kernels {
// Consumer thread 128 issues the SharedMid TMA after its griddepcontrol.wait
// (load_shared_down_input); the bytes complete slot 0's FULL, whose acquire
// carries that ordering to the MMA issuer.
__device__ inline void op_shared_down(Context &c, KernelArgs const &k, int role) {
  if (c.tid == 128)
    load_shared_down_input(c, k);
  consume_shared_down_tile(c, k.a, role);
}
} // namespace moe_b1::kernels
