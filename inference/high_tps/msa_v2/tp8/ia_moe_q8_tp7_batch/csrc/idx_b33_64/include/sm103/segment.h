#pragma once
// The request-count range of this op root's kernel instances (segments.h):
// segment 4, B = 33 .. 64.
#include "segments.h"

namespace m3batch {
namespace seg {
constexpr int kThisSegment = 4;
using ThisRange = SegmentRange<kThisSegment>;
} // namespace seg
} // namespace m3batch
