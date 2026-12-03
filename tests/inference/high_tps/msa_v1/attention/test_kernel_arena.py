"""Host-only checks of the Attention kernel arenas a TP4 context owns: one per kernel family and
request count, shared by every runner of the context, released with the context."""

import pytest
import torch

from inference.high_tps.msa_v1.attention.communication import AttentionTpContext

CPU = torch.device("cpu")


def test_one_arena_per_family_and_request_count():
    context = AttentionTpContext()
    first = context.kernel_arena("attention", 2, 4096, CPU)
    assert first.dtype == torch.uint8 and first.numel() == 4096 and not first.any()
    first.fill_(7)  # a call's state stays with the arena
    assert context.kernel_arena("attention", 2, 4096, CPU) is first
    others = [context.kernel_arena("attention", 3, 4096, CPU),
              context.kernel_arena("mega_attention", 2, 4096, CPU)]
    assert all(arena is not first and not arena.any() for arena in others)
    with pytest.raises(ValueError, match="another size"):
        context.kernel_arena("attention", 2, 8192, CPU)


def test_close_releases_the_arenas(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    context = AttentionTpContext()
    context.kernel_arena("attention", 1, 1024, CPU)
    context.close()
    assert not context.arenas
    with pytest.raises(RuntimeError, match="closed"):
        context.kernel_arena("attention", 1, 1024, CPU)


def test_contexts_compare_without_their_arenas():
    lhs, rhs = AttentionTpContext(), AttentionTpContext()
    lhs.kernel_arena("attention", 1, 1024, CPU)
    assert lhs == rhs
