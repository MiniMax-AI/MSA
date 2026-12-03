"""The Q4KV4 two-kernel tests read the score surface of ``select=True`` runs, which a fused window does not write:
every test module of this package runs on the two-kernel route unless it sets ``FUSED_TOPK = True``."""

import pytest

from inference.msa_v2.indexer import _fused_topk


@pytest.fixture(autouse=True)
def _two_kernel_route(request, monkeypatch):
    if getattr(request.module, "FUSED_TOPK", False):
        return
    monkeypatch.setattr(_fused_topk, "claim_window", lambda ctx: None)
