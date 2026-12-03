#pragma once
// This kernel serves calls of 3 or 4 requests (both groups holding requests), at most 32 call
// tokens; the TP8 combine pushes each token's partial to all four ranks of its group.
#define DENSE_NS mega_dense_mlp_b3_4
#define DENSE_TOKEN_CAPACITY 32
