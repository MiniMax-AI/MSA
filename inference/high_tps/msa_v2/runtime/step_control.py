"""Step control of the decode step: the embedding gather of the step's input rows and the integer control words written
after the verify head (next position, next input token, emitted tokens, stop flag). One CUDA kernel, two launch sites
per step; see ``csrc/include/sm103/step_control.h``.

Error reporting: a sticky int32 device word owned by this object. Bit 1: a gathered token outside the vocabulary
(the row is zero-filled); bit 2: an accept length outside [1, 8] (indices are clamped). The host reads it between
bursts, never inside a capture.
"""

from __future__ import annotations

import torch

ERR_TOKEN = 1
ERR_ACCEPT = 2


def describe_errors(bits: int) -> str:
    names = [name for bit, name in ((ERR_TOKEN, "token id outside the vocabulary (row zero-filled)"),
                                    (ERR_ACCEPT, "accept length outside [1, 8] (indices clamped)")) if bits & bit]
    return "; ".join(names) or "none"


class StepControl:
    """The step control kernel of one rank."""

    def __init__(self) -> None:
        self._ext = None
        self.error_flag: torch.Tensor | None = None
        self.vocab_size = 0

    def plan(self, *, device: torch.device, vocab_size: int) -> None:
        from inference.high_tps.msa_v2._build import load_extension

        device = torch.device(device)
        self._ext = load_extension("runtime", device)
        self.error_flag = torch.zeros(1, dtype=torch.int32, device=device)
        self.vocab_size = int(vocab_size)

    def _flag(self) -> torch.Tensor:
        if self.error_flag is None or self._ext is None:
            raise RuntimeError("StepControl.plan() first")
        return self.error_flag

    def embed_gather(self, tokens: torch.Tensor, table: torch.Tensor, x: torch.Tensor) -> None:
        """``x[i] = table[tokens[i]]`` for every token (one kernel launch)."""

        flag = self._flag()
        self._ext.embed_gather(tokens, table, x, min(self.vocab_size, int(table.size(0))), flag)

    def step_ctl(self, *, target_predict: torch.Tensor, accept_len: torch.Tensor, past_in: torch.Tensor,
                 chunk_next_tokens: torch.Tensor, eos_ids: torch.Tensor, emit_mode: torch.Tensor, teacher_rows: torch.Tensor,
                 past_out: torch.Tensor, past_draft: torch.Tensor, pos_verify_out: torch.Tensor, pos_draft: torch.Tensor,
                 bonus: torch.Tensor, glue_tokens: torch.Tensor, out_tokens: torch.Tensor, out_counts: torch.Tensor,
                 stop_flag: torch.Tensor) -> None:
        """The control words of one step (one kernel launch).

        With ``a = accept_len``: ``past_out = past_in + a``, ``pos_verify_out[j] = past_out + j``, ``bonus =
        target_predict[a - 1]`` and, by ``emit_mode``, none / the last / all of ``target_predict[0 .. a - 1]`` appended
        to ``out_tokens`` (``out_counts`` gets the number); ``stop_flag`` is raised when an emitted token is in
        ``eos_ids``.
        """

        self._ext.step_ctl(target_predict, accept_len, past_in, chunk_next_tokens, eos_ids, emit_mode, teacher_rows, past_out,
                           past_draft, pos_verify_out, pos_draft, bonus, glue_tokens, out_tokens, out_counts, stop_flag,
                           self._flag())

    def errors(self) -> int:
        """Sticky error bits (host sync)."""

        return int(self._flag().item())

    def close(self) -> None:
        self.error_flag = None
        self._ext = None


__all__ = ["ERR_ACCEPT", "ERR_TOKEN", "StepControl", "describe_errors"]
