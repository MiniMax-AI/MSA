#pragma once
// The request-count range of this op root's kernel instances (segments.h):
// segment 2, B = 9 .. 16.
#include "segments.h"

namespace m3batch {
namespace seg {
constexpr int kThisSegment = 2;
using ThisRange = SegmentRange<kThisSegment>;
} // namespace seg
} // namespace m3batch
