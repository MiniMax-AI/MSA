"""Correctness of the DSpark draft step on the 8 SM103 GPUs of one node (``dspark_draft_tp8``) against the PyTorch
tensor-parallel reference split over 8 ranks (16 of the 128 query heads, 2560 of the 20480 FFN channels, 896 of the 7168 fc
outputs and 25008 of the 200064 vocab rows per rank).

Every rank builds the same synthetic draft checkpoint: MXFP8 projections with UE8M0 group scales, BF16 norms, fc and markov
matrices, and a BF16 embedding table. Each rank also builds its own lm_head shard. A context is committed in chunks of up to
eight rows, and drafts are checked at several context lengths, including ones on either side of the 2041-key window edge.

1. **Commit.** The context K / V caches match the reference's context K / V within the MXFP8 activation-rounding budget. Rows
   that were never committed stay zero.
2. **Backbone.** On the kernel's own context caches, the final-normed rows match the reference within the budget of the
   kernels' BF16 attention probabilities in P @ V and their contracted multiply-adds.
3. **Head.** The reference re-runs the 7 markov steps on the kernel's final rows, conditioning step i on the kernel's pick
   i - 1. Every pick must be the step maximum within two BF16 units of the maximum. Where the reference's step margin exceeds
   that, the pick must equal the reference's id.
4. **Device step.** The device-resident step, captured in one CUDA graph per verify parity and driven by control words, must
   give bit-identical ids, final rows and caches to the host-driven commit + draft.
5. **Ranks and repeats.** Every rank holds byte-identical ids, final rows and caches, and a repeated draft is bitwise
   reproducible.
6. **Plan checks.** A plan whose checks fail on one rank raises on every rank (no rank waits in the arena exchange).

Consecutive host-driven commits are separated by a barrier of the ranks (the commit's calling contract).
"""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist

from inference.high_tps.msa_v2.tp8.dspark_draft_tp8 import DSparkDraftDecodeTp8Wrapper, draft_plan_tensors
from inference.high_tps.msa_v2.tp8.dspark_draft_tp8.interface import VOCAB_SHARD, WORLD_SIZE
from tests.inference.high_tps.msa_v2.common import (
    Tp16Context,
    assert_identical_across_ranks,
    deadline,
    make_generator,
)
from tests.inference.high_tps.msa_v2.conftest import require_world
from tests.inference.high_tps.msa_v2.dspark_reference import (
    BF16,
    F32,
    FEATURES,
    HEAD_DIM,
    HIDDEN,
    LAYERS,
    ROWS,
    DSparkDraftReferenceTp16,
    bf16_ulp,
    quantize_mxfp8,
)

pytestmark = [pytest.mark.gpu, pytest.mark.high_tps_perf]

WEIGHT_SEED = 9101
STEP_SEED = 9203
VOCAB = 200064
MASK_TOKEN_ID = 200058
Q_ROWS = 128 * HEAD_DIM  # all query heads
FFN = 20480
PASTS = (5, 64, 777, 2041, 2042, 2600)
CAPACITY = 2600 + 64
CACHE_RTOL = 2.0**-6  # MXFP8 group decisions of the normed hidden rows
# The kernels keep BF16 attention probabilities in P @ V and contract multiply-adds; after five layers this leaves a 6-8 %
# relative deviation of the final rows from the FP32-softmax reference (also on the real checkpoint).
HIDDEN_RTOL = 2.0**-3
HEAD_ULPS = 2.0  # lm_head and markov bias accumulation order: one BF16 rounding each
DEVICE_STEPS = 12
TEST_DEADLINE_SECONDS = 600.0


def _mx(gen: torch.Generator, rows: int, cols: int, std: float) -> tuple[torch.Tensor, torch.Tensor]:
    w = torch.randn(rows, cols, generator=gen, device=gen.device) * std
    return quantize_mxfp8(w)


def _bf16(gen: torch.Generator, shape: tuple[int, ...], std: float) -> torch.Tensor:
    return (torch.randn(shape, generator=gen, device=gen.device) * std).to(BF16)


def _checkpoint(device: torch.device) -> dict[str, torch.Tensor]:
    """The full draft checkpoint (identical on every rank)."""

    gen = make_generator(device, WEIGHT_SEED)
    w: dict[str, torch.Tensor] = {}
    for layer in range(LAYERS):
        p = f"layers.{layer}.decoder_layer."
        for name, rows, cols in (
            ("self_attn.q_proj", Q_ROWS, HIDDEN),
            ("self_attn.k_proj", HEAD_DIM, HIDDEN),
            ("self_attn.v_proj", HEAD_DIM, HIDDEN),
            ("self_attn.o_proj", HIDDEN, Q_ROWS),
            ("mlp.gate_proj", FFN, HIDDEN),
            ("mlp.up_proj", FFN, HIDDEN),
            ("mlp.down_proj", HIDDEN, FFN),
        ):
            codes, scales = _mx(gen, rows, cols, cols**-0.5)
            w[p + name + ".weight"], w[p + name + ".weight_scale_inv"] = codes, scales
        for name, n in (
            ("input_layernorm", HIDDEN),
            ("post_attention_layernorm", HIDDEN),
            ("self_attn.q_norm", HEAD_DIM),
            ("self_attn.k_norm", HEAD_DIM),
        ):
            w[p + name + ".weight"] = _bf16(gen, (n,), 0.1)
    w["fc.weight"] = _bf16(gen, (HIDDEN, FEATURES * HIDDEN), (FEATURES * HIDDEN) ** -0.5)
    w["hidden_norm.weight"] = _bf16(gen, (HIDDEN,), 0.1)
    w["final_norm.weight"] = _bf16(gen, (HIDDEN,), 0.1)
    w["markov_head.markov_w1.weight"] = _bf16(gen, (VOCAB, 256), 0.05)
    w["markov_head.markov_w2.weight"] = _bf16(gen, (VOCAB, 256), 0.05)
    return w


def _rope(device: torch.device) -> torch.Tensor:
    inv_freq = 1.0 / (500000.0 ** (torch.arange(0, 64, 2, dtype=F32, device=device) / 64))
    freqs = torch.arange(CAPACITY, dtype=F32, device=device)[:, None] * inv_freq[None, :]
    return torch.cat([freqs.cos(), freqs.sin()], dim=1).contiguous()


class _Draft:
    """The synthetic checkpoint, two planned wrappers (host-driven and device-resident) and the reference."""

    def __init__(self, ctx: Tp16Context) -> None:
        dev = ctx.device
        self.ctx = ctx
        self.checkpoint = _checkpoint(dev)
        gen = make_generator(dev, WEIGHT_SEED + 1)
        self.embed = _bf16(gen, (VOCAB, HIDDEN), 1.0)
        gen = make_generator(dev, WEIGHT_SEED + 2 + ctx.rank)
        self.lm_head = _bf16(gen, (VOCAB_SHARD, HIDDEN), 0.05)
        self.rope = _rope(dev)
        self.aux8 = torch.zeros(FEATURES, 8, HIDDEN, dtype=BF16, device=dev)
        ops = draft_plan_tensors(self.checkpoint, rank=ctx.rank, world_size=ctx.world_size, device=dev)
        common = dict(
            rank=ctx.rank,
            world_size=ctx.world_size,
            device=dev,
            weights=ops,
            embed_table=self.embed,
            lm_head_shard=self.lm_head,
            rope=self.rope,
            aux8=self.aux8,
            cache_capacity=CAPACITY,
            mask_token_id=MASK_TOKEN_ID,
        )
        self.host = DSparkDraftDecodeTp8Wrapper()
        self.host.plan(**common)
        self.device_step = DSparkDraftDecodeTp8Wrapper()
        self.device_step.plan(**common)
        self.reference = DSparkDraftReferenceTp16(
            self.checkpoint,
            rank=ctx.rank,
            world_size=ctx.world_size,
            embed_table=self.embed,
            lm_head_shard=self.lm_head,
            rope=self.rope,
            cache_capacity=CAPACITY,
            mask_token_id=MASK_TOKEN_ID,
            device=dev,
        )
        self.step_gen = make_generator(dev, STEP_SEED)

    def random_aux(self, rows: int) -> torch.Tensor:
        """Fill aux8 rows 0 .. rows - 1 (the same on every rank) and return them as [rows, 5, 7168]."""

        self.aux8.normal_(generator=self.step_gen)
        return self.aux8[:, :rows].permute(1, 0, 2).contiguous()

    def random_token(self) -> int:
        return int(torch.randint(0, VOCAB, (1,), generator=self.step_gen, device=self.ctx.device))

    def close(self) -> None:
        self.host.close()
        self.device_step.close()


@pytest.fixture(scope="module")
def draft(tp16: Tp16Context):
    require_world(tp16, WORLD_SIZE)
    with deadline(TEST_DEADLINE_SECONDS, "DSpark draft TP8 plan"):
        state = _Draft(tp16)
    yield state
    with deadline(TEST_DEADLINE_SECONDS, "DSpark draft TP8 close"):
        state.close()


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).norm() / b.float().norm().clamp(min=1e-30))


def _commit_both(d: _Draft, wrappers, start: int, rows: int) -> None:
    aux = d.random_aux(rows)
    for w in wrappers:
        w.commit(start, rows)
    # the commit's calling contract: consecutive host-driven commits are separated by a collective synchronization (the runtime
    # replays the verify step between them)
    torch.cuda.synchronize(d.ctx.device)
    dist.barrier()
    d.reference.commit(aux, start)


def _check_head(d: _Draft, hidden: torch.Tensor, anchor: int, ids: torch.Tensor) -> int:
    """Check the kernel's picks against the reference markov steps; returns the number of confident steps."""

    m = d.reference.markov(hidden, anchor, ids)
    tol = HEAD_ULPS * bf16_ulp(m["best"])
    confident = 0
    for i in range(ROWS):
        pick = int(ids[i])
        assert 0 <= pick < VOCAB, f"step {i}: id {pick} outside the vocabulary"
        assert float(m["picked"][i]) >= float(m["best"][i] - tol[i]), (
            f"step {i}: pick {pick} value {float(m['picked'][i])} vs max {float(m['best'][i])} (id {int(m['best_id'][i])})"
        )
        if float(m["best"][i] - m["second"][i]) > float(tol[i]):
            confident += 1
            assert pick == int(m["best_id"][i]), f"step {i}: pick {pick} vs the clear maximum {int(m['best_id'][i])}"
    return confident


def check_matches_reference(d: _Draft, tp16: Tp16Context) -> None:
    report = []
    with deadline(TEST_DEADLINE_SECONDS, "DSpark draft vs reference"):
        d.host.reset()
        length = 0
        for past in PASTS:
            while length < past:
                rows = min(8, past - length)
                _commit_both(d, (d.host,), length, rows)
                length += rows
            anchor = d.random_token()
            ids = d.host.draft(anchor, past).clone()
            hidden = d.host.hidden.clone()
            torch.cuda.synchronize(tp16.device)
            k_kernel = [d.host.context_cache(layer)[0] for layer in range(LAYERS)]
            v_kernel = [d.host.context_cache(layer)[1] for layer in range(LAYERS)]
            worst_cache = 0.0
            for layer in range(LAYERS):
                for name, kern, ref in (
                    ("k", k_kernel[layer], d.reference.k_cache[layer]),
                    ("v", v_kernel[layer], d.reference.v_cache[layer]),
                ):
                    rel = _rel(kern[:past], ref[:past])
                    worst_cache = max(worst_cache, rel)
                    assert rel <= CACHE_RTOL, f"P={past} layer {layer} {name} cache rel {rel:.3e}"
                    assert bool((kern[past:] == 0).all()), f"P={past} layer {layer} {name}: uncommitted rows written"
            ref_hidden = d.reference.backbone(anchor, past, k_kernel, v_kernel)
            rel = _rel(hidden, ref_hidden)
            assert torch.isfinite(hidden.float()).all(), f"P={past}: non-finite final rows"
            assert rel <= HIDDEN_RTOL, f"P={past}: final rows rel {rel:.3e}"
            confident = _check_head(d, hidden, anchor, ids)
            again = d.host.draft(anchor, past).clone()
            torch.cuda.synchronize(tp16.device)
            for i in range(ROWS):
                assert int(again[i]) == int(ids[i]), f"P={past}: repeated draft differs at step {i}"
            assert torch.equal(d.host.hidden, hidden), f"P={past}: repeated draft final rows differ"
            gathered = torch.empty(tp16.world_size, ROWS, dtype=torch.int32, device=tp16.device)
            dist.all_gather_into_tensor(gathered, ids.view(1, ROWS))
            for r in range(tp16.world_size):
                for i in range(ROWS):
                    assert int(gathered[r, i]) == int(ids[i]), f"P={past}: rank {r} step {i} id differs"
            assert_identical_across_ranks(hidden, f"final rows P={past}")
            for layer in range(LAYERS):
                assert_identical_across_ranks(k_kernel[layer][:past], f"k cache layer {layer} P={past}")
                assert_identical_across_ranks(v_kernel[layer][:past], f"v cache layer {layer} P={past}")
            report.append(f"P={past}: cache rel <= {worst_cache:.2e}, final rows rel {rel:.2e}, {confident}/7 clear steps")
    if tp16.rank == 0:
        print("DSpark draft TP8 vs reference: " + "; ".join(report))


def check_device_step_matches_host(d: _Draft, tp16: Tp16Context) -> None:
    dev = tp16.device
    with deadline(TEST_DEADLINE_SECONDS, "DSpark draft device step"):
        d.host.reset()
        d.device_step.reset()
        length = 0
        while length < 40:
            _commit_both(d, (d.host, d.device_step), length, 8)
            length += 8
        past_verify = torch.zeros(2, dtype=torch.int32, device=dev)
        accept_len = torch.zeros(1, dtype=torch.int32, device=dev)
        draft_tokens = torch.zeros(2, 8, dtype=torch.int32, device=dev)
        d.device_step.bind_step(past_verify, accept_len, draft_tokens)
        stream = torch.cuda.Stream(device=dev)
        stream.wait_stream(torch.cuda.current_stream(dev))
        graphs = []
        for parity in range(2):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                d.device_step.run_step(parity)
            graphs.append(graph)
        torch.cuda.current_stream(dev).wait_stream(stream)
        torch.cuda.synchronize(dev)
        parity = 0
        for step in range(DEVICE_STEPS):
            rows = 1 + step % 8
            anchor = d.random_token()
            d.random_aux(rows)
            d.host.commit(length, rows)
            ids = d.host.draft(anchor, length + rows).clone()
            hidden = d.host.hidden.clone()
            past_verify[parity] = length
            past_verify[1 - parity] = length + rows
            accept_len[0] = rows
            draft_tokens[1 - parity, 0] = anchor
            graphs[parity].replay()
            torch.cuda.synchronize(dev)
            for i in range(ROWS):
                assert int(d.device_step.ids[i]) == int(ids[i]), f"step {step}: device-step id {i} differs"
                assert int(draft_tokens[1 - parity, 1 + i]) == int(ids[i]), f"step {step}: draft_tokens[{1 - parity}][{1 + i}]"
            assert torch.equal(d.device_step.hidden, hidden), f"step {step}: device-step final rows differ"
            for layer in range(LAYERS):
                for a, b in zip(d.device_step.context_cache(layer), d.host.context_cache(layer)):
                    assert torch.equal(a[: length + rows], b[: length + rows]), f"step {step}: layer {layer} cache differs"
            length += rows
            parity = 1 - parity
        assert_identical_across_ranks(draft_tokens, "draft_tokens")


def test_dspark_draft_tp8_matches_reference(draft: _Draft, tp16: Tp16Context) -> None:
    check_matches_reference(draft, tp16)


def test_dspark_draft_tp8_device_step_matches_host(draft: _Draft, tp16: Tp16Context) -> None:
    check_device_step_matches_host(draft, tp16)


def test_dspark_draft_tp8_plan_fails_on_every_rank(tp16: Tp16Context) -> None:
    """One rank passes an lm_head shard of the wrong height: every rank raises from plan(), before the arena exchange."""

    require_world(tp16, WORLD_SIZE)
    dev = tp16.device
    bad_rank = WORLD_SIZE - 1
    rows = VOCAB_SHARD + (8 if tp16.rank == bad_rank else 0)
    with deadline(TEST_DEADLINE_SECONDS, "DSpark draft TP8 plan checks"):
        wrapper = DSparkDraftDecodeTp8Wrapper()
        with pytest.raises(RuntimeError, match=rf"rank\(s\) \[{bad_rank}\]") as failure:
            wrapper.plan(
                rank=tp16.rank,
                world_size=tp16.world_size,
                device=dev,
                weights={},
                embed_table=torch.zeros(1, HIDDEN, dtype=BF16, device=dev),
                lm_head_shard=torch.zeros(rows, 1, dtype=BF16, device=dev),
                rope=torch.zeros(CAPACITY, 64, dtype=F32, device=dev),
                aux8=torch.zeros(FEATURES, 8, HIDDEN, dtype=BF16, device=dev),
                cache_capacity=CAPACITY,
                mask_token_id=MASK_TOKEN_ID,
            )
        assert ("lm_head shard has" in str(failure.value)) == (tp16.rank == bad_rank), str(failure.value)
        torch.cuda.synchronize(dev)
        dist.barrier()
