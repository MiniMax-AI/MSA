"""The decode engine of one rank: plan, capture, prefill and the burst loop.

The host only writes control words between graph replays and reads the token ring back once per burst of
``EngineConfig.burst_steps`` steps; every cross-rank exchange happens inside the kernels. All ranks run the same
host program on identical inputs, so their control flow stays in lockstep without host communication.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator

import torch

from inference.high_tps.msa_v2.runtime.config import EngineConfig, GenerationConfig
from inference.high_tps.msa_v2.runtime.prefill import mtp_prefill_schedule, plain_prefill_emit_modes
from inference.high_tps.msa_v2.runtime.state import reset_ring, reset_sequence, write_words
from inference.high_tps.msa_v2.runtime.step_control import describe_errors
from inference.high_tps.msa_v2.runtime.weights import WeightSource


@dataclass
class Burst:
    """Tokens kept from one burst and the tokens emitted by each of its steps (accept lengths in the MTP mode)."""

    token_ids: list[int]
    accept_lengths: list[int]


@dataclass
class Generation:
    """A finished request: every generated token (the prefill's first token included) and the accept length of every
    decode step."""

    token_ids: list[int] = field(default_factory=list)
    accept_lengths: list[int] = field(default_factory=list)


class DecodeEngine:
    """One rank of the decode runtime (16 or 8 ranks, ``EngineConfig.world_size``). ``plan()``, ``capture()`` and
    ``close()`` are collective."""

    def __init__(self, cfg: EngineConfig, rank: int, device: torch.device) -> None:
        self.cfg, self.rank, self.device = cfg, rank, torch.device(device)
        if cfg.mode == "mtp":
            from inference.high_tps.msa_v2.runtime.mtp_step import MtpStep

            self.step = MtpStep(cfg, rank, self.device)
        else:
            from inference.high_tps.msa_v2.runtime.plain_step import PlainStep

            self.step = PlainStep(cfg, rank, self.device)
        self.parity = 0
        self.past = 0
        self.first_token: int | None = None

    # -- setup -----------------------------------------------------------------------------------------------------------
    def plan(self, weights: WeightSource) -> None:
        self.step.plan(weights)

    def capture(self) -> None:
        self.step.capture()
        self.parity = 0

    @property
    def state(self):
        return self.step.state

    # -- host words ------------------------------------------------------------------------------------------------------
    def _replay(self, name: str) -> None:
        self.step.graphs[f"{name}[{self.parity}]"].replay()
        self.parity ^= 1

    def _readback(self) -> tuple[list[int], list[int], bool]:
        """One device-to-host copy of the token ring, the per-step counts, the stop flag and the step-control error word."""

        c = self.state.control
        flag = self.step.step_control.error_flag
        packed = torch.cat([c.out_tokens, c.out_counts, c.stop_flag, flag]).cpu().tolist()
        a, b = c.out_tokens.numel(), c.out_counts.numel()
        errors = packed[a + b + 1]
        if errors:
            raise RuntimeError(f"step control reported: {describe_errors(errors)}")
        n, steps = packed[0], packed[a]
        return packed[1:1 + n], packed[a + 1:a + 1 + steps], bool(packed[a + b])

    def reset(self) -> None:
        """Start a new request: position 0, empty token ring (and an empty draft context in the MTP mode)."""

        reset_sequence(self.state)
        self.parity = 0
        self.past = 0
        self.first_token = None
        if self.cfg.mode == "mtp":
            self.step.reset()

    # -- prefill ---------------------------------------------------------------------------------------------------------
    def prefill(self, prompt: list[int]) -> int:
        """Push the prompt through the step graphs and return the first generated token."""

        if len(prompt) + 1 > self.cfg.max_context:
            raise ValueError(f"the prompt ({len(prompt)} tokens) does not fit max_context = {self.cfg.max_context}")
        self.reset()
        c = self.state.control
        if self.cfg.mode == "mtp":
            for words in mtp_prefill_schedule(prompt):
                write_words(c.chunk_tokens if words.graph == "chunk" else c.draft_tokens[self.parity], words.tokens)
                write_words(c.chunk_next_tokens, words.next_tokens)
                c.accept_override.fill_(words.accept_override)
                c.teacher_rows.fill_(words.teacher_rows)
                c.emit_mode.fill_(words.emit_mode)
                reset_ring(self.state)
                self._replay(words.graph)
                self.step.commit(8 * words.chunk, words.accept_override)
        else:
            c.accept_override.zero_()
            c.teacher_rows.zero_()
            for token, emit in zip(prompt, plain_prefill_emit_modes(len(prompt))):
                write_words(c.draft_tokens[self.parity, 0:1], [token])
                c.emit_mode.fill_(emit)
                reset_ring(self.state)
                self._replay("step")
        tokens, counts, _ = self._readback()
        if len(tokens) != 1 or counts != [1]:
            raise RuntimeError(f"the prefill emitted {tokens} / {counts}; expected exactly one token")
        c.accept_override.zero_()
        c.teacher_rows.zero_()
        c.emit_mode.fill_(2)
        self.past = len(prompt)
        self.first_token = tokens[0]
        return tokens[0]

    # -- decode ----------------------------------------------------------------------------------------------------------
    def decode(self, gen: GenerationConfig) -> Iterator[Burst]:
        """Generate after ``prefill()``; yields the kept tokens of every burst until the request ends.

        The request ends at ``gen.max_new_tokens`` generated tokens (the first token included) or, unless
        ``gen.ignore_eos``, at the first emitted stop token.
        """

        if self.first_token is None:
            raise RuntimeError("decode() needs a prefill() first")
        if gen.acceptance is not None and self.cfg.mode != "mtp":
            raise ValueError("an acceptance policy applies to the MTP mode only")
        c = self.state.control
        eos = () if gen.ignore_eos else tuple(gen.eos_token_ids)
        c.eos_ids.fill_(-1)
        if eos:
            c.eos_ids[:len(eos)].copy_(torch.as_tensor(eos, dtype=torch.int32))
        generated = 1
        if generated >= gen.max_new_tokens or self.first_token in eos:
            return
        mtp = self.cfg.mode == "mtp"
        if mtp:
            c.draft_tokens[self.parity, 1:8].copy_(self.step.draft_tokens(self.first_token, self.past))
        reset_ring(self.state)
        step = 0
        done = False
        while not done:
            for _ in range(self.cfg.burst_steps):
                parity = self.parity
                if gen.acceptance is not None:
                    c.accept_override.fill_(int(gen.acceptance.accept_length(step)))
                self._replay("step")
                if mtp:
                    self.step.graphs[f"loop[{parity}]"].replay()
                step += 1
            tokens, counts, stop = self._readback()
            reset_ring(self.state)
            kept: list[int] = []
            accepted: list[int] = []
            pos = 0
            for n in counts:
                accepted.append(n)
                for token in tokens[pos:pos + n]:
                    kept.append(token)
                    generated += 1
                    if token in eos or generated >= gen.max_new_tokens:
                        done = True
                        break
                pos += n
                if done:
                    break
            self.past += sum(counts)
            if stop and eos:
                done = True
            yield Burst(kept, accepted)
        if gen.acceptance is not None:
            c.accept_override.zero_()

    def generate(self, prompt: list[int], gen: GenerationConfig) -> Generation:
        out = Generation(token_ids=[self.prefill(prompt)])
        for burst in self.decode(gen):
            out.token_ids.extend(burst.token_ids)
            out.accept_lengths.extend(burst.accept_lengths)
        return out

    def close(self) -> None:
        self.step.close()


__all__ = ["Burst", "DecodeEngine", "Generation"]
