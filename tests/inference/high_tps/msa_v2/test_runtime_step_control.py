"""The step control kernel of the decode runtime against its host mirror (``runtime_reference.emulate_step_ctl``).

Every rank checks the same random word sets on its own GPU: accept lengths inside and outside [1, 8], all emit modes,
teacher rows 0..8, stop tokens hit and missed, ring positions near the trash slot and int32 wrap-around of the
position; plus the embedding gather with valid and out-of-range token ids.
"""

from __future__ import annotations

import random

import pytest
import torch

from tests.inference.high_tps.msa_v2.common import Tp16Context
from tests.inference.high_tps.msa_v2.runtime_reference import ERR_TOKEN, emulate_step_ctl

pytestmark = [pytest.mark.gpu, pytest.mark.high_tps_perf]

WORD_SETS = 1200
CHAIN = 1
RING = 1 + 8 * 8 + 1
COUNTS = 1 + 8 + 1


def _words(rnd: random.Random) -> dict:
    a = rnd.choice([1, 2, 3, 4, 5, 6, 7, 8, 1, 8, 0, 9, -3])
    past = rnd.choice([0, 1, 7, 2047, 16384, 196607, 2**31 - 3, rnd.randrange(0, 1 << 20)])
    predict = [rnd.randrange(0, 200064) for _ in range(8)]
    eos = [-1] * 8
    if rnd.random() < 0.5:
        eos[rnd.randrange(8)] = predict[rnd.randrange(8)]
    return {"target_predict": predict, "accept_len": a, "past_in": past,
            "chunk_next_tokens": [rnd.randrange(0, 200064) for _ in range(8)], "eos_ids": eos,
            "emit_mode": rnd.choice([0, 1, 2, 2]), "teacher_rows": rnd.randrange(0, 9),
            "count_tok": rnd.choice([0, 1, 30, 57, 60, 63, 64]), "count_cnt": rnd.choice([0, 1, 5, 7, 8, 9]),
            "stop": rnd.choice([0, 0, 1])}


def test_step_control_matches_mirror(tp16: Tp16Context) -> None:
    from inference.high_tps.msa_v2.runtime.step_control import StepControl

    dev = tp16.device
    sc = StepControl()
    sc.plan(device=dev, vocab_size=200064)
    i32 = {"dtype": torch.int32, "device": dev}
    rnd = random.Random(4242)
    try:
        for case in range(WORD_SETS):
            w = _words(rnd)
            out_tokens = [w["count_tok"]] + [-7] * (RING - 1)
            out_counts = [w["count_cnt"]] + [-7] * (COUNTS - 1)
            t = {k: torch.tensor(v, **i32) for k, v in (("target_predict", w["target_predict"]), ("chunk_next_tokens", w["chunk_next_tokens"]),
                                                       ("eos_ids", w["eos_ids"]))}
            accept_len, past_in = torch.tensor([w["accept_len"]], **i32), torch.tensor([w["past_in"]], **i32)
            emit, teacher = torch.tensor([w["emit_mode"]], **i32), torch.tensor([w["teacher_rows"]], **i32)
            past_out, bonus, stop = torch.zeros(1, **i32), torch.zeros(1, **i32), torch.tensor([w["stop"]], **i32)
            past_draft, pos_draft = torch.zeros(CHAIN, **i32), torch.zeros(CHAIN, 1, dtype=torch.int64, device=dev)
            pos_verify, glue = torch.zeros(8, dtype=torch.int64, device=dev), torch.zeros(8, **i32)
            ring_t, counts_t = torch.tensor(out_tokens, **i32), torch.tensor(out_counts, **i32)
            sc.error_flag.zero_()
            sc.step_ctl(target_predict=t["target_predict"], accept_len=accept_len, past_in=past_in,
                        chunk_next_tokens=t["chunk_next_tokens"], eos_ids=t["eos_ids"], emit_mode=emit, teacher_rows=teacher,
                        past_out=past_out, past_draft=past_draft, pos_verify_out=pos_verify, pos_draft=pos_draft, bonus=bonus,
                        glue_tokens=glue, out_tokens=ring_t, out_counts=counts_t, stop_flag=stop)
            ref = emulate_step_ctl(target_predict=w["target_predict"], accept_len=w["accept_len"], past_in=w["past_in"],
                                   chunk_next_tokens=w["chunk_next_tokens"], eos_ids=w["eos_ids"], emit_mode=w["emit_mode"],
                                   teacher_rows=w["teacher_rows"], chain=CHAIN, out_tokens=out_tokens, out_counts=out_counts,
                                   stop_flag=w["stop"], error_flag=0)
            tag = f"case {case}: {w}"
            assert int(past_out.item()) == ref["past_out"], tag
            assert pos_verify.tolist() == ref["pos_verify_out"], tag
            assert past_draft.tolist() == ref["past_draft"], tag
            assert pos_draft.view(-1).tolist() == ref["past_draft"], tag
            assert glue.tolist() == ref["glue_tokens"], tag
            assert int(bonus.item()) == ref["bonus"], tag
            assert int(stop.item()) == ref["stop_flag"], tag
            assert sc.errors() == ref["error_flag"], tag
            got_ring = ring_t.tolist()
            assert got_ring[:-1] == out_tokens[:-1], tag  # the trash slot's last writer is unspecified
            assert counts_t.tolist()[:-1] == out_counts[:-1], tag
    finally:
        sc.close()


def test_embed_gather_rows(tp16: Tp16Context) -> None:
    from inference.high_tps.msa_v2.runtime.step_control import StepControl

    dev = tp16.device
    sc = StepControl()
    sc.plan(device=dev, vocab_size=4096)
    gen = torch.Generator(device=dev).manual_seed(77)
    table = torch.randn(5000, 7168, generator=gen, device=dev).to(torch.bfloat16)
    try:
        for rows in (1, 8):
            for trial in range(64):
                ids = torch.randint(0, 4096, (rows,), generator=gen, device=dev, dtype=torch.int32)
                bad = trial % 4 == 3
                if bad:
                    ids[trial % rows] = 4096 + trial  # outside the vocabulary bound: zero row + error bit
                x = torch.full((rows, 7168), 3.0, dtype=torch.bfloat16, device=dev)
                sc.error_flag.zero_()
                sc.embed_gather(ids, table, x)
                for r in range(rows):
                    tok = int(ids[r])
                    if tok < 4096:
                        assert torch.equal(x[r], table[tok]), f"rows {rows} trial {trial} row {r}"
                    else:
                        assert not x[r].any(), f"rows {rows} trial {trial} row {r}"
                assert sc.errors() == (ERR_TOKEN if bad else 0)
    finally:
        sc.close()
