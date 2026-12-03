// Probe kernels of the SM-to-domain table.
#pragma once

namespace ops_common {

__device__ __forceinline__ unsigned read_sm_id() {
  unsigned id;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(id));
  return id;
}

__device__ __forceinline__ long long read_clock() {
  long long cycles;
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(cycles)::"memory");
  return cycles;
}

// Every CTA keeps its SM busy for `spin_cycles`, so that the grid spreads over all SMs of the
// launching context, and then records the id of the SM it ran on.
__global__ void record_sm_ids(unsigned *sm_ids, long long spin_cycles) {
  long long const start = read_clock();
  while (read_clock() - start < spin_cycles) {
  }
  if (threadIdx.x == 0) {
    sm_ids[blockIdx.x] = read_sm_id();
  }
}

// Each CTA follows `steps` links of the pointer chain `chain` from its entry in `position`: every
// load depends on the previous one and bypasses L1, so with a chain far larger than L2 every link
// is one DRAM access. Records the SM id and the elapsed cycles and stores where the walk stopped,
// so that the next launch continues the walk.
__global__ void chase_pointer_chain(int const *chain, int *position, unsigned *sm_ids,
                                    long long *cycles, int steps) {
  if (threadIdx.x != 0) {
    return;
  }
  int index = position[blockIdx.x];
  long long const start = read_clock();
  for (int step = 0; step < steps; ++step) {
    index = __ldcg(chain + index);
  }
  // The store consumes the last load, so the clock below is read after it completed.
  position[blockIdx.x] = index;
  long long const stop = read_clock();
  sm_ids[blockIdx.x] = read_sm_id();
  cycles[blockIdx.x] = stop - start;
}

} // namespace ops_common
