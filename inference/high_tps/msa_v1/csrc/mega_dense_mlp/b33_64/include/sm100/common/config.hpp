#pragma once
// This kernel serves calls of 33 to 64 requests (both groups holding requests), at most 512 call
// tokens in six FC1 token parts of at most 128 tokens.
#define DENSE_NS mega_dense_mlp_b33_64
#define DENSE_TOKEN_CAPACITY 512
#define DENSE_PART_TOKENS 128
