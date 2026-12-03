// The request-count range of the kernel instances of this build (the segment.h the extension's
// include path resolves first: a segment root's, or common's for the kernels of every B); the host
// checks it against the segment it launches.
#include "kernel_entry.h"
#include "segment.h"

extern "C" {
// Writes (segment, b_min, b_max); segment -1 for the whole-range instances of the kernel roots
// moe, attn, idx (every B).
void tp7b_segment_range(int *segment, int *b_min, int *b_max) {
  *segment = m3batch::seg::kThisSegment;
  *b_min = m3batch::seg::ThisRange::kBMin;
  *b_max = m3batch::seg::ThisRange::kBMax;
}
}
