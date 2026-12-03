#pragma once
// This kernel serves calls of 5 to 16 requests (n_0 + n_1 <= 16, both groups holding requests), at
// most 128 call tokens; the TP8 combine runs in owner mode (each output tile reduced by one rank of
// each group).
#define DENSE_NS mega_dense_mlp_b5_16
#define DENSE_TOKEN_CAPACITY 128
