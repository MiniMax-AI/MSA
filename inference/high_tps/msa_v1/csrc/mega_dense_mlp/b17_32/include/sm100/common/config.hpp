#pragma once
// This kernel serves calls of 17 to 32 requests (both groups holding requests), at most 256 call
// tokens in six FC1 token parts of at most 48 tokens.
#define DENSE_NS mega_dense_mlp_b17_32
#define DENSE_TOKEN_CAPACITY 256
#define DENSE_PART_TOKENS 48
