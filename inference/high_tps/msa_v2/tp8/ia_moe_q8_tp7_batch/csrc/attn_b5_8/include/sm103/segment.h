#pragma once
// The request-count range of this op root's kernel instances (segments.h):
// segment 1, B = 5 .. 8.
#include "segments.h"

namespace m3batch {
namespace seg {
constexpr int kThisSegment = 1;
using ThisRange = SegmentRange<kThisSegment>;
} // namespace seg
} // namespace m3batch
