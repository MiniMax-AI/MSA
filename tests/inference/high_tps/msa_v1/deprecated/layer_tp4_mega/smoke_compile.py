"""Compile the migrated whole-layer variant without a TP4 allocation."""

import torch

from inference.high_tps.msa_v1.deprecated.common.jit import get_m3_decode_variant


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("a CUDA GPU is required")
    get_m3_decode_variant()
    print("PASS high-TPS whole-layer JIT compilation", flush=True)


if __name__ == "__main__":
    main()
