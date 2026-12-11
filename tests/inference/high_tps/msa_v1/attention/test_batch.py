"""Multi-request calls of the non-mega Attention backend (1..32 requests per call) on four GPUs.

The suite of tests.inference.high_tps.msa_v1.mega_attention.test_batch run on the non-mega
backend (create_attention_runner(backend=None)): every request count 1..32 against the
independent references, mixed KV lengths, determinism, alternation of the six extensions on one
TP4 context, CUDA Graph replay with per-request KV-length changes, strided pages, the
wait-deadline build and contract rejections; then (--cross-kind, on by default here) calls of the
non-mega and the mega modules interleaved on the same context and one CUDA Graph mixing both.

    ALLOW_JIT=1 torchrun --standalone --nproc-per-node=4 \\
        -m tests.inference.high_tps.msa_v1.attention.test_batch [--quick] [--cross-kind off]
"""

from tests.inference.high_tps.msa_v1.mega_attention.test_batch import main

if __name__ == "__main__":
    main(default_backend="non-mega")
