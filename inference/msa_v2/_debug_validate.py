"""Opt-in content checks of MSA v2 inference metadata.

``MSA_V2_DEBUG_VALIDATE=1`` makes the public wrappers run their
``validate_metadata()`` checks from ``plan()``/``refresh()`` (request
metadata) and ``run()`` (each layer's TopK). The checks read device tensors
back to the host, so the default path never runs them. The variable is read
once at import, and the checks are skipped while a CUDA Graph is being
captured.
"""

from __future__ import annotations

import os

import torch

ENABLED = os.environ.get("MSA_V2_DEBUG_VALIDATE", "0") == "1"


def debug_validate_enabled() -> bool:
    """Whether the caller should run its content checks now."""
    return ENABLED and not torch.cuda.is_current_stream_capturing()
