#pragma once
// The request-count range of this op root's kernel instances (segments.h):
// segment 3, B = 17 .. 32.
#include "segments.h"

namespace m3batch {
namespace seg {
constexpr int kThisSegment = 3;
using ThisRange = SegmentRange<kThisSegment>;
} // namespace seg
} // namespace m3batch
