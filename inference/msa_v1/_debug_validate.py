"""Opt-in content checks of MSA v1 inference metadata.

``MSA_V1_DEBUG_VALIDATE=1`` makes the sparse decode wrappers check their
metadata contents in ``plan()`` (TopK prefix, causality, uniqueness and page
mappings) and the KV cache page coverage in ``run()``. The checks read device
tensors back to the host, so the default path never runs them. The variable
is read once at import, and the checks are skipped while a CUDA Graph is
being captured.
"""

from __future__ import annotations

import os

import torch

ENABLED = os.environ.get("MSA_V1_DEBUG_VALIDATE", "0") == "1"


def debug_validate_enabled() -> bool:
    """Whether the caller should run its content checks now."""
    return ENABLED and not torch.cuda.is_current_stream_capturing()
