#pragma once
// The request-count range of the kernel instances built from the kernel roots (moe/, attn/, idx/):
// every request count of the layout (no segment). Each segment root <kernel>_b<min>_<max>/ holds
// its own segment.h naming its segment (segments.h), found first on its extension's include path.
#include "segments.h"

namespace m3batch {
namespace seg {
constexpr int kThisSegment = -1;
using ThisRange = FullRange;
} // namespace seg
} // namespace m3batch
