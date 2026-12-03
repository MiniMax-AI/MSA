// The attention kernel's entries for a test extension built without the attention kernel's unit
// (rank 0's index -> MoE chain of tp7_batch_indexer_overlap.py, which launches no attention). The
// host API links them as plain symbols: kernels_init finds nothing to initialize and launch_ia
// refuses the call.
#include "kernel_entry.h"

extern "C" int tp7b_attn_init(int) { return 0; }

extern "C" int tp7b_attn_launch(const m3ia::MegaArgs *, const m3ia::MegaArgs *, int, cudaStream_t) {
  return int(cudaErrorNotSupported);
}
