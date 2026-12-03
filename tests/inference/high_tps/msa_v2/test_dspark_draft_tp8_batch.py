"""Correctness of the batched DSpark draft step (``dspark_draft_tp8_batch``: up to 64 requests per step, a 2048-row
context ring per request and layer) on the 8 SM103 GPUs of one node.

The synthetic checkpoint, the PyTorch tensor-parallel reference and the tolerances are those of the single-request test
(``test_dspark_draft_tp8``):

1. **Reference.** Host-driven commits and drafts of one request (request id and request slot both non-zero) at contexts
   on either side of the window edge and past the ring wrap: the context K / V rows the ring holds match the reference
   within the MXFP8 budget, the final-normed rows (rows 0 .. 6 of ``hidden``: a host-driven draft is a call of one
   request) match the reference backbone on the kernel's caches, every markov pick is the step maximum within two BF16
   units (equal to the reference id where the margin is clear), a repeated draft is bitwise reproducible and every rank
   holds byte-identical ids, rows and caches.
2. **Batch.** For every request count B = 2 .. 64 (the slot list a permutation of B of the 64 request ids, 1 .. 8
   accepted rows per request, contexts on both sides of the ring wrap): the device-resident step over the request table
   (a CUDA graph captured for 64 slots on even B, an eager step with ``requests_cap = B`` on odd B) gives every request,
   bit for bit, the ids, final rows, draft-token row and context rows of its single-request host-driven commit + draft.
3. **Smaller plans and a shared context.** Wrappers planned for R = 2, 17, 63 requests (``max_requests``), and a
   device-resident wrapper reading the context caches of a host-driven one (``shared_context``), give every request of
   their steps the outputs of its single-request step bit for bit.
4. **1M context.** A request committed host-driven to P = 2^20 - 3 (rope table and cache capacity past 1M): the context
   rows of its window and its final rows against the reference, a repeated draft reproducible, the device-resident step
   of it and a short request equal to their single-request steps.
5. **Plan and step checks.** Arguments outside the batched build's range are refused before any collective; rank-local
   problems are agreed by every rank before the arena exchange; a second ``plan()``, a parity outside {0, 1} and step
   words of the wrong dtype, shape, device or layout are refused before any device work.

Host-driven commits follow each other on the stream without a host synchronization or a barrier between them. Every
test draws its aux rows and anchors from its own seeded stream, so a test run alone sees the inputs of the whole-file
run.
"""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist

from inference.high_tps.msa_v2.tp8.dspark_draft_tp8_batch import (
    CONTEXT_RING,
    MAX_REQUESTS,
    MIN_REQUESTS,
    WORLD_SIZE,
    DSparkDraftDecodeTp8BatchWrapper,
    draft_plan_tensors,
    vocab_shard,
)
from tests.inference.high_tps.msa_v2.common import Tp16Context, assert_identical_across_ranks, deadline, make_generator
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
)
from tests.inference.high_tps.msa_v2.test_dspark_draft_tp8 import (
    CACHE_RTOL,
    CAPACITY,
    HIDDEN_RTOL,
    MASK_TOKEN_ID,
    PASTS,
    STEP_SEED,
    TEST_DEADLINE_SECONDS,
    VOCAB,
    WEIGHT_SEED,
    _bf16,
    _check_head,
    _checkpoint,
    _rel,
    _rope,
)

REFERENCE_RID, REFERENCE_SLOT = 5, 3
BATCHES = tuple(range(MIN_REQUESTS, MAX_REQUESTS + 1))
CONTEXT_MAX = 2040  # initial contexts in [8, 2040); 63 steps of at most 8 rows keep every draft inside CAPACITY
# Wrappers planned for fewer requests than the build's 64 and the request counts of their steps (even B: a graph
# captured for R slots; odd B: an eager step with requests_cap = B); their contexts stay short.
SMALL_PLANS = {2: (2,), 17: (2, 9, 16, 17), 63: (2, 33, 62, 63)}
SMALL_CONTEXT_MAX = 700
SHARED_PLANS = (17, 9)  # the host-driven wrapper's R, the R of the device-resident wrapper on its context caches
LONG_PAST = (1 << 20) - 3
LONG_CAPACITY = LONG_PAST + 8 + 64


def _gpu_test(test):
    """The 8-rank tests (the plan-argument checks need no GPU)."""

    return pytest.mark.gpu(pytest.mark.high_tps_perf(test))


class _DraftBatch:
    """The synthetic checkpoint, two planned wrappers (host-driven and device-resident, own context caches) and the
    reference."""

    def __init__(self, ctx: Tp16Context) -> None:
        dev = ctx.device
        self.ctx = ctx
        self.checkpoint = _checkpoint(dev)
        gen = make_generator(dev, WEIGHT_SEED + 1)
        self.embed = _bf16(gen, (VOCAB, HIDDEN), 1.0)
        gen = make_generator(dev, WEIGHT_SEED + 2 + ctx.rank)
        self.lm_head = _bf16(gen, (vocab_shard(WORLD_SIZE), HIDDEN), 0.05)
        self.rope = _rope(dev)
        self.aux8 = torch.zeros(FEATURES, 8 * MAX_REQUESTS, HIDDEN, dtype=BF16, device=dev)
        ops = draft_plan_tensors(self.checkpoint, rank=ctx.rank, world_size=WORLD_SIZE, device=dev)
        self.common = dict(rank=ctx.rank, world_size=WORLD_SIZE, device=dev, weights=ops, embed_table=self.embed,
                           lm_head_shard=self.lm_head, rope=self.rope, aux8=self.aux8, cache_capacity=CAPACITY,
                           mask_token_id=MASK_TOKEN_ID)
        self.host = DSparkDraftDecodeTp8BatchWrapper()
        self.host.plan(**self.common)
        self.device_step = DSparkDraftDecodeTp8BatchWrapper()
        self.device_step.plan(**self.common)
        self.reference = DSparkDraftReferenceTp16(self.checkpoint, rank=ctx.rank, world_size=WORLD_SIZE,
                                                  embed_table=self.embed, lm_head_shard=self.lm_head, rope=self.rope,
                                                  cache_capacity=CAPACITY, mask_token_id=MASK_TOKEN_ID, device=dev)
        self.step_gen = make_generator(dev, STEP_SEED)

    def random_aux(self, slot: int, rows: int, aux8: torch.Tensor | None = None) -> torch.Tensor:
        """Fill aux8 rows ``0 .. rows - 1`` of request slot ``slot`` (the same on every rank; default: the fixture's
        aux8); returns them as [rows, 5, 7168]."""

        aux8 = self.aux8 if aux8 is None else aux8
        block = aux8[:, 8 * slot:8 * slot + 8]
        block.normal_(generator=self.step_gen)
        return block[:, :rows].permute(1, 0, 2).contiguous()

    def plan_pair(self, requests: int, *, capacity: int = CAPACITY, rope: torch.Tensor | None = None,
                  shared_requests: int | None = None):
        """(host-driven wrapper, device-resident wrapper, the host-driven wrapper's aux8, the device-resident one's)
        planned for ``requests`` requests on this checkpoint (one aux8 for both); with ``shared_requests`` the
        device-resident wrapper is planned for that many requests on the host-driven wrapper's context caches
        (``shared_context``) with an aux8 of its own."""

        aux8 = torch.zeros(FEATURES, 8 * requests, HIDDEN, dtype=BF16, device=self.ctx.device)
        args = dict(self.common, aux8=aux8, cache_capacity=capacity, rope=self.rope if rope is None else rope)
        host = DSparkDraftDecodeTp8BatchWrapper()
        host.plan(**args, max_requests=requests)
        dev = DSparkDraftDecodeTp8BatchWrapper()
        if shared_requests is None:
            dev.plan(**args, max_requests=requests)
            return host, dev, aux8, aux8
        step_aux8 = torch.zeros(FEATURES, 8 * shared_requests, HIDDEN, dtype=BF16, device=self.ctx.device)
        dev.plan(**dict(args, aux8=step_aux8), max_requests=shared_requests, shared_context=host)
        return host, dev, aux8, step_aux8

    def random_token(self) -> int:
        return int(torch.randint(0, VOCAB, (1,), generator=self.step_gen, device=self.ctx.device))

    def reseed(self, salt: int) -> None:
        """A test's own stream of aux rows and anchors: a test run alone draws the inputs of the whole-file run."""

        self.step_gen = make_generator(self.ctx.device, STEP_SEED + salt)

    def close(self) -> None:
        self.host.close()
        self.device_step.close()


@pytest.fixture(scope="module")
def draft_batch(tp16: Tp16Context):
    require_world(tp16, WORLD_SIZE)
    with deadline(TEST_DEADLINE_SECONDS, "DSpark draft TP8 batch plan"):
        state = _DraftBatch(tp16)
    assert state.host.world_size == WORLD_SIZE and state.host.max_requests == MAX_REQUESTS
    yield state
    with deadline(TEST_DEADLINE_SECONDS, "DSpark draft TP8 batch close"):
        state.close()


def _commit(d: _DraftBatch, wrappers, rid: int, start: int, rows: int, slot: int,
            aux8: torch.Tensor | None = None) -> torch.Tensor:
    aux = d.random_aux(slot, rows, aux8)
    for w in wrappers:
        w.commit(start, rows, rid=rid, slot=slot)
    return aux


def _window(past: int) -> tuple[int, int]:
    """The committed positions the ring still holds before a draft at ``past``."""

    return max(0, past - CONTEXT_RING), past


def _absolute_caches(w: DSparkDraftDecodeTp8BatchWrapper, rid: int, past: int, capacity: int = CAPACITY):
    """The kernel's context rows of request ``rid`` as absolute-position tensors [capacity, 256] (zero outside the
    window)."""

    lo, hi = _window(past)
    ks, vs = [], []
    for layer in range(LAYERS):
        k, v = w.context_rows(layer, rid, lo, hi)
        k_full = torch.zeros(capacity, HEAD_DIM, dtype=BF16, device=k.device)
        v_full = torch.zeros(capacity, HEAD_DIM, dtype=BF16, device=k.device)
        k_full[lo:hi], v_full[lo:hi] = k, v
        ks.append(k_full)
        vs.append(v_full)
    return ks, vs


@_gpu_test
def test_dspark_draft_tp8_batch_matches_reference(draft_batch: _DraftBatch, tp16: Tp16Context) -> None:
    d, rid, slot, report = draft_batch, REFERENCE_RID, REFERENCE_SLOT, []
    d.reseed(0)
    with deadline(TEST_DEADLINE_SECONDS, "DSpark draft TP8 batch vs reference"):
        d.host.reset(rid)
        length = 0
        for past in PASTS:
            while length < past:
                rows = min(8, past - length)
                aux = _commit(d, (d.host,), rid, length, rows, slot)
                d.reference.commit(aux, length)
                length += rows
            anchor = d.random_token()
            ids = d.host.draft(anchor, past, rid=rid, slot=slot).clone()
            hidden = d.host.hidden[:ROWS].clone()  # the call's rows: a host-driven draft serves one request
            torch.cuda.synchronize(tp16.device)
            lo, hi = _window(past)
            k_kernel, v_kernel = _absolute_caches(d.host, rid, past)
            worst_cache = 0.0
            for layer in range(LAYERS):
                for name, kern, ref in (("k", k_kernel[layer], d.reference.k_cache[layer]),
                                        ("v", v_kernel[layer], d.reference.v_cache[layer])):
                    rel = _rel(kern[lo:hi], ref[lo:hi])
                    worst_cache = max(worst_cache, rel)
                    assert rel <= CACHE_RTOL, f"P={past} layer {layer} {name} cache rel {rel:.3e}"
            rel = _rel(hidden, d.reference.backbone(anchor, past, k_kernel, v_kernel))
            assert torch.isfinite(hidden.float()).all(), f"P={past}: non-finite final rows"
            assert rel <= HIDDEN_RTOL, f"P={past}: final rows rel {rel:.3e}"
            confident = _check_head(d, hidden, anchor, ids)
            again = d.host.draft(anchor, past, rid=rid, slot=slot).clone()
            torch.cuda.synchronize(tp16.device)
            assert torch.equal(again, ids), f"P={past}: repeated draft differs"
            assert torch.equal(d.host.hidden[:ROWS], hidden), f"P={past}: repeated final rows"
            assert_identical_across_ranks(ids, f"ids P={past}")
            assert_identical_across_ranks(hidden, f"final rows P={past}")
            for layer in range(LAYERS):
                assert_identical_across_ranks(k_kernel[layer][lo:hi], f"k cache layer {layer} P={past}")
                assert_identical_across_ranks(v_kernel[layer][lo:hi], f"v cache layer {layer} P={past}")
            report.append(f"P={past}: cache rel <= {worst_cache:.2e}, final rows rel {rel:.2e}, {confident}/7 clear")
    if tp16.rank == 0:
        print("DSpark draft TP8 batch vs reference: " + "; ".join(report))


class _Table:
    """The request table words of the device-resident step of a wrapper planned for ``requests`` requests."""

    def __init__(self, device: torch.device, requests: int = MAX_REQUESTS) -> None:
        i32 = {"dtype": torch.int32, "device": device}
        self.num_requests = torch.full((1,), MIN_REQUESTS, **i32)
        self.slots = torch.arange(requests, **i32)
        self.past_verify = torch.zeros(2, requests, **i32)
        self.accept_len = torch.ones(requests, **i32)
        self.draft_tokens = torch.zeros(2, requests, 8, **i32)

    def bind(self, w: DSparkDraftDecodeTp8BatchWrapper) -> None:
        w.bind_step(self.past_verify, self.accept_len, self.draft_tokens, num_requests=self.num_requests,
                    slots=self.slots)


def _capture_steps(w: DSparkDraftDecodeTp8BatchWrapper, requests_cap: int, device: torch.device):
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    graphs = []
    for parity in range(2):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            w.run_step(parity, requests_cap)
        graphs.append(graph)
    torch.cuda.current_stream(device).wait_stream(stream)
    torch.cuda.synchronize(device)
    return graphs


def _build_contexts(d: _DraftBatch, wrappers, lengths: dict[int, int], aux8: torch.Tensor | None = None) -> None:
    """Host-driven commits of every request ``rid`` to ``lengths[rid]`` rows on each of ``wrappers``."""

    for w in wrappers:
        for rid in lengths:
            w.reset(rid)
    for rid, n in lengths.items():
        length = 0
        while length < n:
            rows = min(8, n - length)
            _commit(d, wrappers, rid, length, rows, 0, aux8)
            length += rows


def _step_matches_single_steps(d: _DraftBatch, host: DSparkDraftDecodeTp8BatchWrapper,
                               step: DSparkDraftDecodeTp8BatchWrapper, table: _Table, graphs, lengths: dict[int, int],
                               perm: list[int], parity: int, gen: torch.Generator, label: str,
                               aux8: torch.Tensor | None = None, step_aux8: torch.Tensor | None = None) -> None:
    """One device-resident step of ``step`` over the requests ``perm`` (slot -> request id; 1 .. 8 accepted rows each;
    a replay of ``graphs[parity]`` on even B when graphs are given, else an eager step with requests_cap = B) against
    every request's single-request host-driven commit + draft on ``host``, bit for bit; advances ``lengths``. The
    host-driven commits fill ``aux8``; a device-resident wrapper with an aux8 of its own (``step_aux8``) gets the same
    rows."""

    batch, dev = len(perm), d.ctx.device
    rows = {rid: int(r) for rid, r in zip(perm, torch.randint(1, 9, (batch,), generator=gen))}
    single = {}
    for slot, rid in enumerate(perm):  # the single-request steps: host-driven commit + draft of each request
        anchor = d.random_token()
        _commit(d, (host,), rid, lengths[rid], rows[rid], slot, aux8)
        ids = host.draft(anchor, lengths[rid] + rows[rid], rid=rid, slot=slot).clone()
        single[rid] = {"anchor": anchor, "ids": ids, "hidden": host.hidden[:ROWS].clone()}
    for slot, rid in enumerate(perm):  # the step's table: the aux rows of every slot are still in place
        table.slots[slot] = rid
        table.past_verify[parity, rid] = lengths[rid]
        table.past_verify[1 - parity, rid] = lengths[rid] + rows[rid]
        table.accept_len[rid] = rows[rid]
        table.draft_tokens[1 - parity, rid, 0] = single[rid]["anchor"]
        table.draft_tokens[1 - parity, rid, 1:].zero_()
    table.num_requests.fill_(batch)
    if step_aux8 is not None and step_aux8 is not aux8:
        step_aux8.copy_(aux8[:, :step_aux8.shape[1]])
    step.ids.zero_()
    step.hidden.zero_()
    if graphs is not None and batch % 2 == 0:
        graphs[parity].replay()
    else:
        step.run_step(parity, batch)
    torch.cuda.synchronize(dev)
    for slot, rid in enumerate(perm):
        want = single[rid]
        lo, hi = _window(lengths[rid] + rows[rid])
        assert torch.equal(step.ids[ROWS * slot:ROWS * slot + ROWS], want["ids"]), (
            f"{label}: ids of request {rid} (slot {slot}) differ from its single-request step")
        assert torch.equal(table.draft_tokens[1 - parity, rid, 1:], want["ids"]), (
            f"{label}: draft_tokens[{1 - parity}][{rid}][1..7] differ from its single-request step")
        assert torch.equal(step.hidden[ROWS * slot:ROWS * slot + ROWS], want["hidden"]), (
            f"{label}: final rows of request {rid} differ from its single-request step")
        for layer in range(LAYERS):
            for name, a, b in zip("kv", step.context_rows(layer, rid, lo, hi), host.context_rows(layer, rid, lo, hi)):
                assert torch.equal(a, b), f"{label}: layer {layer} {name} context of request {rid} differs"
    assert_identical_across_ranks(step.ids[:ROWS * batch], f"{label} ids")
    assert_identical_across_ranks(step.hidden[:ROWS * batch], f"{label} final rows")
    for rid in perm:
        lengths[rid] += rows[rid]


@_gpu_test
def test_dspark_draft_tp8_batch_matches_single_request_steps(draft_batch: _DraftBatch, tp16: Tp16Context) -> None:
    """Every request of a device-resident step of B requests gets the outputs of its own host-driven step."""

    d, dev = draft_batch, tp16.device
    d.reseed(1)
    gen = torch.Generator().manual_seed(STEP_SEED + 64)
    lengths = {rid: int(x) for rid, x in enumerate(torch.randint(8, CONTEXT_MAX, (MAX_REQUESTS,), generator=gen))}
    report = []
    with deadline(TEST_DEADLINE_SECONDS, "DSpark draft TP8 batch contexts"):
        _build_contexts(d, (d.host, d.device_step), lengths)
        table = _Table(dev)
        table.bind(d.device_step)
        graphs = _capture_steps(d.device_step, MAX_REQUESTS, dev)
    parity = 0
    for batch in BATCHES:
        label = f"DSpark draft TP8 B={batch}"
        perm = torch.randperm(MAX_REQUESTS, generator=gen)[:batch].tolist()  # slot -> request id
        with deadline(TEST_DEADLINE_SECONDS, label):
            _step_matches_single_steps(d, d.host, d.device_step, table, graphs, lengths, perm, parity, gen, label)
        parity = 1 - parity
        report.append(f"B={batch} {'graph' if batch % 2 == 0 else 'eager'}")
    assert max(lengths.values()) + ROWS <= CAPACITY
    if tp16.rank == 0:
        print(f"DSpark draft TP8 batch: {len(report)} request counts bitwise equal to the single-request steps")


@_gpu_test
def test_dspark_draft_tp8_batch_smaller_plans_and_shared_context(draft_batch: _DraftBatch, tp16: Tp16Context) -> None:
    """Wrappers planned for R = 2, 17, 63 requests, and a device-resident wrapper of R = 9 on the context caches of a
    host-driven wrapper of R = 17 (shared_context): every request of their steps gets the outputs of its own
    host-driven step."""

    d, dev = draft_batch, tp16.device
    d.reseed(2)
    gen = torch.Generator().manual_seed(STEP_SEED + 65)
    cases = [(f"R={r}", r, None, batches) for r, batches in SMALL_PLANS.items()]
    host_r, step_r = SHARED_PLANS
    cases.append((f"shared context R={host_r} / R={step_r}", host_r, step_r, (2, step_r)))
    for name, requests, shared, batches in cases:
        label = f"DSpark draft TP8 batch {name}"
        served = shared or requests  # the request ids and slots both wrappers serve
        with deadline(TEST_DEADLINE_SECONDS, f"{label} plan"):
            host, step, aux8, step_aux8 = d.plan_pair(requests, shared_requests=shared)
        try:
            with deadline(TEST_DEADLINE_SECONDS, f"{label} contexts"):
                lengths = {rid: int(x) for rid, x in
                           enumerate(torch.randint(8, SMALL_CONTEXT_MAX, (served,), generator=gen))}
                # a shared context is written through the host-driven wrapper only
                _build_contexts(d, (host,) if shared else (host, step), lengths, aux8)
                table = _Table(dev, served)
                table.bind(step)
                graphs = _capture_steps(step, served, dev)
            parity = 0
            for batch in batches:
                perm = torch.randperm(served, generator=gen)[:batch].tolist()
                with deadline(TEST_DEADLINE_SECONDS, f"{label} B={batch}"):
                    _step_matches_single_steps(d, host, step, table, graphs, lengths, perm, parity, gen,
                                               f"{label} B={batch}", aux8, step_aux8)
                parity = 1 - parity
            del graphs
        finally:
            with deadline(TEST_DEADLINE_SECONDS, f"{label} close"):
                step.close()
                host.close()
    if tp16.rank == 0:
        print(f"DSpark draft TP8 batch: plans of R = {sorted(SMALL_PLANS)} and a shared context bitwise equal to the "
              "single-request steps")


@_gpu_test
def test_dspark_draft_tp8_batch_at_1m_context(draft_batch: _DraftBatch, tp16: Tp16Context) -> None:
    """A request committed host-driven to P = 2^20 - 3 on wrappers whose rope table and cache capacity pass 1M: the
    context rows of its window and its final rows against the reference (the kernel's caches), a repeated draft
    bitwise reproducible, and a device-resident step of it with a short request equal to their single-request steps."""

    d, dev = draft_batch, tp16.device
    d.reseed(3)
    gen = torch.Generator().manual_seed(STEP_SEED + 66)
    rid, short = 1, 0  # the 1M request and a short one (a plan of MIN_REQUESTS requests)
    inv_freq = 1.0 / (500000.0 ** (torch.arange(0, 64, 2, dtype=F32, device=dev) / 64))
    freqs = torch.arange(LONG_CAPACITY, dtype=F32, device=dev)[:, None] * inv_freq[None, :]
    rope = torch.cat([freqs.cos(), freqs.sin()], dim=1).contiguous()
    with deadline(TEST_DEADLINE_SECONDS, "DSpark draft TP8 batch 1M plan"):
        host, step, aux8, _ = d.plan_pair(MIN_REQUESTS, capacity=LONG_CAPACITY, rope=rope)
    saved = (d.reference.rope, d.reference.k_cache, d.reference.v_cache)
    try:
        d.reference.rope = rope
        d.reference.k_cache = [torch.zeros(LONG_CAPACITY, HEAD_DIM, dtype=BF16, device=dev) for _ in range(LAYERS)]
        d.reference.v_cache = [torch.zeros(LONG_CAPACITY, HEAD_DIM, dtype=BF16, device=dev) for _ in range(LAYERS)]
        with deadline(TEST_DEADLINE_SECONDS, "DSpark draft TP8 batch 1M contexts"):
            lo, _ = _window(LONG_PAST)
            for w in (host, step):
                w.reset(rid)
            length = 0
            while length < LONG_PAST:  # the reference commits the rows of the ring window only
                rows = min(8, LONG_PAST - length)
                aux = _commit(d, (host, step), rid, length, rows, 0, aux8)
                if length + rows > lo:
                    d.reference.commit(aux, length)
                length += rows
            _build_contexts(d, (host, step), {short: 300}, aux8)
        with deadline(TEST_DEADLINE_SECONDS, "DSpark draft TP8 batch 1M draft"):
            anchor = d.random_token()
            ids = host.draft(anchor, LONG_PAST, rid=rid, slot=0).clone()
            hidden = host.hidden[:ROWS].clone()
            torch.cuda.synchronize(dev)
            lo, hi = _window(LONG_PAST)
            k_kernel, v_kernel = _absolute_caches(host, rid, LONG_PAST, LONG_CAPACITY)
            for layer in range(LAYERS):
                for name, kern, ref in (("k", k_kernel[layer], d.reference.k_cache[layer]),
                                        ("v", v_kernel[layer], d.reference.v_cache[layer])):
                    rel = _rel(kern[lo:hi], ref[lo:hi])
                    assert rel <= CACHE_RTOL, f"P={LONG_PAST} layer {layer} {name} cache rel {rel:.3e}"
            rel = _rel(hidden, d.reference.backbone(anchor, LONG_PAST, k_kernel, v_kernel))
            assert torch.isfinite(hidden.float()).all(), f"P={LONG_PAST}: non-finite final rows"
            assert rel <= HIDDEN_RTOL, f"P={LONG_PAST}: final rows rel {rel:.3e}"
            confident = _check_head(d, hidden, anchor, ids)
            again = host.draft(anchor, LONG_PAST, rid=rid, slot=0).clone()
            torch.cuda.synchronize(dev)
            assert torch.equal(again, ids), f"P={LONG_PAST}: repeated draft differs"
            assert_identical_across_ranks(ids, f"ids P={LONG_PAST}")
            assert_identical_across_ranks(hidden, f"final rows P={LONG_PAST}")
            del k_kernel, v_kernel
        with deadline(TEST_DEADLINE_SECONDS, "DSpark draft TP8 batch 1M step"):
            table = _Table(dev, MIN_REQUESTS)
            table.bind(step)
            lengths = {rid: LONG_PAST, short: 300}
            _step_matches_single_steps(d, host, step, table, None, lengths, [rid, short], 0, gen,
                                       "DSpark draft TP8 batch 1M step", aux8)
    finally:
        d.reference.rope, d.reference.k_cache, d.reference.v_cache = saved
        with deadline(TEST_DEADLINE_SECONDS, "DSpark draft TP8 batch 1M close"):
            step.close()
            host.close()
    if tp16.rank == 0:
        print(f"DSpark draft TP8 batch at P={LONG_PAST}: final rows rel {rel:.2e}, {confident}/7 clear; the step "
              "bitwise equal to the single-request steps")


@_gpu_test
def test_dspark_draft_tp8_batch_refuses_bad_step_arguments(draft_batch: _DraftBatch, tp16: Tp16Context) -> None:
    """A second plan(), a parity outside {0, 1} and malformed step words are refused before any device work (the
    binding of the previous bind_step stays in place)."""

    d, dev, w = draft_batch, tp16.device, draft_batch.device_step
    with pytest.raises(RuntimeError, match="called twice"):
        w.plan(**d.common)
    t = _Table(dev)
    words = dict(past_verify=t.past_verify, accept_len=t.accept_len, draft_tokens=t.draft_tokens,
                 num_requests=t.num_requests, slots=t.slots)
    for name, bad, error, message in (
        ("past_verify", t.past_verify.t().contiguous(), ValueError, "past_verify must have shape"),
        ("accept_len", t.accept_len.long(), TypeError, "accept_len must have dtype"),
        ("draft_tokens", torch.zeros(2, MAX_REQUESTS, 16, dtype=torch.int32, device=dev)[..., :8], ValueError,
         "draft_tokens must be contiguous"),
        ("num_requests", torch.full((2,), MIN_REQUESTS, dtype=torch.int32, device=dev), ValueError,
         "num_requests must have shape"),
        ("slots", t.slots.cpu(), ValueError, "slots must live on"),
    ):
        args = dict(words, **{name: bad})
        with pytest.raises(error, match=message):
            w.bind_step(args.pop("past_verify"), args.pop("accept_len"), args.pop("draft_tokens"), **args)
    for parity in (-1, 2):
        with pytest.raises(ValueError, match="parity must be 0 or 1"):
            w.run_step(parity)


def _plan_arguments(**overrides) -> dict:
    """CPU placeholders for every plan argument (shaped for the checks that run before any collective), then
    ``overrides``."""

    args = dict(rank=0, world_size=WORLD_SIZE, device=torch.device("cpu"), weights={},
                embed_table=torch.zeros(1, HIDDEN, dtype=BF16),
                lm_head_shard=torch.zeros(vocab_shard(WORLD_SIZE), 1, dtype=BF16),
                rope=torch.zeros(CAPACITY, 64, dtype=F32), cache_capacity=CAPACITY, mask_token_id=MASK_TOKEN_ID)
    args.update(overrides)
    if "aux8" not in args:  # the aux rows follow max_requests
        requests = min(max(int(args.get("max_requests") or MAX_REQUESTS), 1), MAX_REQUESTS)
        args["aux8"] = torch.zeros(FEATURES, 8 * requests, HIDDEN, dtype=BF16)
    return args


@pytest.mark.parametrize("overrides,message", [
    ({"max_requests": 1}, "max_requests must lie in"),
    ({"max_requests": MAX_REQUESTS + 1}, "max_requests must lie in"),
    ({"world_size": 16}, "built for TP8"),
], ids=["one_request", "too_many", "world16"])
def test_dspark_draft_tp8_batch_plan_refuses_out_of_range_arguments(overrides, message) -> None:
    """Arguments every rank passes alike are refused with ValueError before any collective (no GPU needed)."""

    with pytest.raises(ValueError, match=message):
        DSparkDraftDecodeTp8BatchWrapper().plan(**_plan_arguments(**overrides))


@pytest.mark.parametrize("overrides,message", [
    ({"lm_head_shard": torch.zeros(vocab_shard(WORLD_SIZE) + 8, 1, dtype=BF16)},
     rf"lm_head_shard must be .* \[{vocab_shard(WORLD_SIZE) + 8}, 1\]"),
    ({"rope": torch.zeros(CAPACITY - 1, 64, dtype=F32)}, "rope must be"),
    ({"aux8": torch.zeros(FEATURES, 8, HIDDEN, dtype=BF16)}, "aux8 must be"),
    ({"cache_capacity": 0}, "cache_capacity must be positive"),
    ({}, "device must be a CUDA device"),
], ids=["shard_rows", "rope_rows", "aux_rows", "capacity", "cpu_device"])
def test_dspark_draft_tp8_batch_plan_reports_rank_local_problems(overrides, message) -> None:
    """Problems one rank can have alone are agreed by every rank (one all_gather_object before the arena exchange;
    without a process group the rank raises at once): RuntimeError naming every problem, before the extension is loaded
    (no GPU needed)."""

    with pytest.raises(RuntimeError, match=message):
        DSparkDraftDecodeTp8BatchWrapper().plan(**_plan_arguments(**overrides))
    if not dist.is_initialized():
        with pytest.raises(RuntimeError, match="torch.distributed must be initialized"):
            DSparkDraftDecodeTp8BatchWrapper().plan(**_plan_arguments(**overrides))
