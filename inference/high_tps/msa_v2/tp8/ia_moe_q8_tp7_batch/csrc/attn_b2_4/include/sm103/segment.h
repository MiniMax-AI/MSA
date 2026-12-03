#pragma once
// The request-count range of this op root's kernel instances (segments.h):
// segment 0, B = 2 .. 4.
#include "segments.h"

namespace m3batch {
namespace seg {
constexpr int kThisSegment = 0;
using ThisRange = SegmentRange<kThisSegment>;
} // namespace seg
} // namespace m3batch
