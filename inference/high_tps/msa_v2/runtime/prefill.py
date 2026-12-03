"""Prefill schedules: how a prompt is pushed through the decode step graphs.

MTP mode, prompt ``t_0 .. t_(n-1)``, chunks of eight rows at positions ``[8c, 8c + 8)``:

* full chunks ``c = 0 .. (n - 1) // 8 - 1`` run the chunk graph with ``chunk_tokens = t[8c : 8c + 8]``,
  ``chunk_next_tokens = t[8c + 1 : 8c + 9]``, ``accept_override = 8``, ``teacher_rows = 8`` and ``emit_mode = 0``:
  every row is committed and nothing is emitted;
* the last chunk (``k = n - 8 c_last`` valid rows, ``1 <= k <= 8``) runs the step graph with the chunk (padded with
  token 0) as its draft tokens, ``accept_override = k``, ``teacher_rows = k - 1`` and ``emit_mode = 1``: it commits the
  ``k`` rows and emits the prediction of row ``k - 1``, the first generated token.

Rows written beyond the prompt by the padding are overwritten by the first decode step before anything reads them.

Plain mode: one single-token step per prompt token, ``emit_mode = 0`` except for the last token (``emit_mode = 2``),
whose prediction is the first generated token.
"""

from __future__ import annotations

from dataclasses import dataclass

from inference.high_tps.msa_v2.runtime.config import VERIFY_TOKENS


@dataclass(frozen=True)
class ChunkWords:
    """Host words written before one MTP prefill replay."""

    chunk: int
    graph: str  # "chunk" or "step"
    tokens: tuple[int, ...]  # chunk_tokens (chunk graph) or the draft tokens of the step graph
    next_tokens: tuple[int, ...]  # chunk_next_tokens
    accept_override: int
    teacher_rows: int
    emit_mode: int


def _rows(prompt: list[int], start: int, pad_token: int) -> tuple[int, ...]:
    rows = prompt[start:start + VERIFY_TOKENS]
    return tuple(rows + [pad_token] * (VERIFY_TOKENS - len(rows)))


def mtp_prefill_schedule(prompt: list[int], pad_token: int = 0) -> list[ChunkWords]:
    if not prompt:
        raise ValueError("the prompt must hold at least one token")
    full = (len(prompt) - 1) // VERIFY_TOKENS
    k = len(prompt) - full * VERIFY_TOKENS
    words = [ChunkWords(c, "chunk", _rows(prompt, c * VERIFY_TOKENS, pad_token), _rows(prompt, c * VERIFY_TOKENS + 1, pad_token),
                        VERIFY_TOKENS, VERIFY_TOKENS, 0) for c in range(full)]
    words.append(ChunkWords(full, "step", _rows(prompt, full * VERIFY_TOKENS, pad_token),
                            _rows(prompt, full * VERIFY_TOKENS + 1, pad_token), k, k - 1, 1))
    return words


def plain_prefill_emit_modes(prompt_len: int) -> list[int]:
    """The emit mode of every single-token prefill step."""

    if prompt_len < 1:
        raise ValueError("the prompt must hold at least one token")
    return [0] * (prompt_len - 1) + [2]


__all__ = ["ChunkWords", "mtp_prefill_schedule", "plain_prefill_emit_modes"]
