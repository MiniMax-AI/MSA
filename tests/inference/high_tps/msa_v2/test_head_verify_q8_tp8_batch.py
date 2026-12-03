"""Correctness of the batched verify-step head (``head_verify_q8_tp8_batch``: eight rows per request, 2 .. 64 requests
per call, the lm_head shard as one tensor-core GEMM over the call's rows) on the 8 SM103 GPUs of one node.

Three weight sets: ``gauss`` (N(0, 1 / 7168) rows), ``planted`` (gauss with designed rows for the requests 40 ..:
exact ties inside one GEMM tile, between a tile split over two CTAs and a whole tile, across the rank edge, at local
ids 16383 / 16384, in the last tile and at the two ends of the vocabulary; near ties of 1 .. 4 BF16 units; winners at
tile and shard edges) and ``negshift`` (gauss - 0.02). Requests: random rows, one request whose rows sum to zero (every
logit +0: the smallest id must win with a +0 logit), two requests of positive offset rows; draft tokens that match the
predictions for a varying prefix length and every fifth request with an accept override.

Per weight set, the call of all 64 requests (slots in request order; the drafts match that weight set's predictions for
a varying prefix length) is checked against a reference on the kernel's own ``hidden_norm`` rows: the FP64 logits
against every rank's BF16 shard give the global maximum (the smaller id on ties); the kernel's pick must be within two
BF16 units of it and equal to its id where the margin over the runner-up exceeds that; ``top_logit`` is within one BF16
unit of BF16(the reference logit of the pick); ``accept_len`` follows the accept rule; ``hidden_norm`` lies in the BF16
band of the torch RMSNorm; every output is finite and byte-identical on the eight ranks. Then for every B = 2 .. 64 (a
random choice and order of B request ids; ``rows_cap = 8 B``; eager, and a replayed CUDA graph for some B) every
request's rows and accept length equal, bit for bit, those of the 64-request call. Wrappers planned for fewer requests
(``max_requests`` R = 2, 17, 63) give every request of their calls the rows of the 64-request call bit for bit. Every
test builds its own inputs from the module's fixed draws, so a test run alone sees the inputs of the whole-file run.
The plan checks (geometry, a missing process group, a rank-local operand problem agreed by every rank) need no GPU work.
"""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist

from inference.high_tps.msa_v2.tp8.head_verify_q8_tp8_batch import (
    MAX_REQUESTS,
    MIN_REQUESTS,
    WORLD_SIZE,
    HeadVerifyDecodeTp8BatchWrapper,
    max_requests,
    vocab_shard,
)
from tests.inference.high_tps.msa_v2.common import (
    HEAD_RMS_EPS,
    STEP_DEADLINE_SECONDS,
    Tp16Context,
    assert_finite,
    assert_identical_across_ranks,
    deadline,
    head_verify_chain_accept,
)
from tests.inference.high_tps.msa_v2.conftest import require_world

Q, H, V = 8, 7168, 200064
R = MAX_REQUESTS
ROWS = Q * R
SHARD = V // WORLD_SIZE  # 25008
# The GEMM's partition (head_gemm_layout.h): 128-row tiles, 64-wide K stages, the tile-major (tile, stage) units split
# evenly over the 148 CTAs (a tile may be split between two CTAs).
TILE, STAGES, GRID = 128, H // 64, 148
TILES = -(-SHARD // TILE)
UNITS = TILES * STAGES
ALPHA = 16.0  # planted logit (random logits have a standard deviation of about 1)
REFERENCE_ULPS = 2.0
NORM_RTOL = 2.0**-6
INPUT_SEED, WEIGHT_SEED, ORDER_SEED = 1234, 5000, 77
GRAPH_BATCHES = (2, 3, 8, 9, 16, 17, 32, 33, 63, 64)
# Wrappers planned for fewer requests than the build's 64, and the request counts of their calls.
SMALL_PLANS = {2: (2,), 17: (2, 9, 16, 17), 63: (2, 33, 62, 63)}
ZERO_REQUEST, PLANT_REQUEST = 5, 40
WEIGHT_SETS = ("gauss", "planted", "negshift")


def _gpu_test(test):
    """The 8-rank tests (the argument checks need no GPU)."""

    return pytest.mark.gpu(pytest.mark.high_tps_perf(test))


def _bf16_ulp(x: torch.Tensor) -> torch.Tensor:
    mag = x.abs().double().clamp(min=2.0**-120)
    return torch.exp2(torch.floor(torch.log2(mag)) - 7.0)


def _split_tiles() -> set[int]:
    """Tiles whose stages two CTAs share."""

    out = set()
    for cta in range(1, GRID):
        unit = UNITS * cta // GRID
        if unit % STAGES:
            out.add(unit // STAGES)
    return out


class _Table:
    """The capacity-sized buffers of one call of a wrapper planned for ``requests`` requests."""

    def __init__(self, dev: torch.device, requests: int = R) -> None:
        i32, bf16 = {"dtype": torch.int32, "device": dev}, {"dtype": torch.bfloat16, "device": dev}
        rows = Q * requests
        self.requests = requests
        self.hidden = torch.zeros(rows, H, **bf16)
        self.residual = torch.zeros(rows, H, **bf16)
        self.draft = torch.zeros(requests, Q, **i32)
        self.override = torch.zeros(requests, **i32)
        self.num_requests = torch.full((1,), MIN_REQUESTS, **i32)
        self.slots = torch.arange(requests, **i32)
        self.predict = torch.zeros(rows, **i32)
        self.accept = torch.zeros(requests, **i32)
        self.hidden_norm = torch.zeros(rows, H, **bf16)
        self.top = torch.zeros(rows, dtype=torch.float32, device=dev)

    def place(self, rids: list[int], hidden: torch.Tensor, residual: torch.Tensor, draft: torch.Tensor,
              override: torch.Tensor) -> None:
        idx = torch.tensor(rids, device=hidden.device, dtype=torch.long)
        n = Q * len(rids)
        self.hidden[:n].copy_(hidden[idx].reshape(-1, H))
        self.residual[:n].copy_(residual[idx].reshape(-1, H))
        self.draft.copy_(draft[:self.requests])
        self.override.copy_(override[:self.requests])
        self.slots.zero_()
        self.slots[:len(rids)].copy_(idx.to(torch.int32))
        self.num_requests.fill_(len(rids))
        for out in (self.predict, self.accept, self.top, self.hidden_norm):
            out.zero_()

    def run(self, w: HeadVerifyDecodeTp8BatchWrapper, rows_cap: int) -> None:
        w.run(self.hidden, self.residual, self.draft, self.override, num_requests=self.num_requests, slots=self.slots,
              rows_cap=rows_cap, target_predict=self.predict, accept_len=self.accept, hidden_norm=self.hidden_norm,
              top_logit=self.top)

    def by_request(self, rids: list[int]) -> dict[int, dict[str, torch.Tensor]]:
        out = {}
        for b, rid in enumerate(rids):
            rows = slice(Q * b, Q * b + Q)
            out[rid] = {"predict": self.predict[rows].clone(), "top": self.top[rows].clone(),
                        "hidden_norm": self.hidden_norm[rows].clone(), "accept": self.accept[rid:rid + 1].clone()}
        return out


def _reference_top2(hidden_norm: torch.Tensor, shard64: torch.Tensor, rank: int) -> dict[str, torch.Tensor]:
    """FP64 logits of ``hidden_norm`` [n, H] against every rank's shard: the global maximum and its id (the smaller id
    on ties), the runner-up value and this rank's logits. Collective."""

    logits = hidden_norm.double() @ shard64.T
    top = torch.topk(logits, 2, dim=1)
    local = torch.stack([top.values[:, 0], (top.indices[:, 0] + rank * SHARD).double(), top.values[:, 1]], dim=1)
    gathered = torch.empty(WORLD_SIZE, *local.shape, dtype=torch.float64, device=hidden_norm.device)
    dist.all_gather_into_tensor(gathered, local.contiguous())
    values = gathered[:, :, 0]
    order = torch.argsort(-values, dim=0, stable=True)  # ties: the smaller rank, i.e. the smaller id
    rows = torch.arange(hidden_norm.shape[0], device=hidden_norm.device)
    winner = order[0]
    best, best_id = values[winner, rows], gathered[winner, rows, 1].long()
    second = torch.maximum(values[order[1], rows], gathered[winner, rows, 2])
    return {"best": best, "best_id": best_id, "second": second, "logits": logits}


def _picked_values(logits: torch.Tensor, pick: torch.Tensor, rank: int) -> torch.Tensor:
    """The FP64 reference logit of every row's picked id (each rank fills the ids of its shard). Collective."""

    lo = rank * SHARD
    mine = (pick >= lo) & (pick < lo + SHARD)
    values = torch.zeros(pick.shape[0], dtype=torch.float64, device=logits.device)
    index = (pick - lo).clamp(0, SHARD - 1)
    rows = torch.arange(pick.shape[0], device=logits.device)
    values[mine] = logits[rows[mine], index[mine]]
    dist.all_reduce(values)
    return values


def _normalized_rows(hidden: torch.Tensor, residual: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
    z = hidden.float() + residual.float()
    rs = torch.rsqrt(z.square().mean(dim=-1, keepdim=True) + HEAD_RMS_EPS)
    return (z * rs * (1.0 + gamma.float())).to(torch.bfloat16)


def _check_call(tag: str, tab: _Table, rids: list[int], ref: dict, gamma: torch.Tensor, rank: int) -> int:
    """The outputs of a call of requests ``rids`` against the reference rows of the 64-request call; returns the rows
    with a clear maximum."""

    n = Q * len(rids)
    predict, top, hidden_norm = tab.predict[:n], tab.top[:n], tab.hidden_norm[:n]
    for name, t in (("target_predict", predict), ("top_logit", top), ("hidden_norm", hidden_norm),
                    ("accept_len", tab.accept)):
        assert_finite(t, f"{tag} {name}")
        assert_identical_across_ranks(t, f"{tag} {name}")
    assert bool(((predict >= 0) & (predict < V)).all()), f"{tag}: target_predict outside the vocabulary"
    norm = _normalized_rows(tab.hidden[:n], tab.residual[:n], gamma).float()
    assert bool(((hidden_norm.float() - norm).abs() <= NORM_RTOL * norm.abs()).all()), f"{tag}: hidden_norm band"
    rows = (torch.tensor(rids, device=predict.device).repeat_interleave(Q) * Q
            + torch.arange(Q, device=predict.device).repeat(len(rids)))
    best, best_id, second = ref["best"][rows], ref["best_id"][rows], ref["second"][rows]
    picked = _picked_values(ref["logits"][rows], predict.long(), rank)
    tol = REFERENCE_ULPS * _bf16_ulp(best)
    low = picked < best - tol
    assert not bool(low.any()), (
        f"{tag}: row {int(low.nonzero()[0])} picks an id more than {REFERENCE_ULPS} BF16 units below the maximum")
    clear = (best - second) > tol
    wrong = clear & (predict.long() != best_id)
    assert not bool(wrong.any()), f"{tag}: row {int(wrong.nonzero()[0]) if wrong.any() else -1} misses a clear maximum"
    rounded = picked.float().to(torch.bfloat16).double()
    off = (top.double() - rounded).abs() > _bf16_ulp(rounded)
    assert not bool(off.any()), f"{tag}: top_logit of row {int(off.nonzero()[0]) if off.any() else -1} off BF16(ref)"
    draft, override, accept, pred = tab.draft.cpu(), tab.override.cpu(), tab.accept.cpu(), predict.cpu()
    for b, rid in enumerate(rids):
        want = head_verify_chain_accept(draft[rid], pred[Q * b:Q * b + Q], int(override[rid]))
        assert int(accept[rid]) == want, f"{tag}: request {rid} accept_len {int(accept[rid])} != rule {want}"
    return int(clear.sum())


def _plant(shard: torch.Tensor, rank: int, hidden_norm: torch.Tensor) -> None:
    """Designed rows: the weight row of a planted id is ``value n / |n|^2`` for the request row ``n`` of its design."""

    split = sorted(_split_tiles())
    whole = [t for t in range(TILES - 1) if t not in split]
    tw, tw2, ts = whole[3], whole[10], split[5]

    def gid(r: int, local: int) -> int:
        return r * SHARD + local

    ulp = float(_bf16_ulp(torch.tensor(ALPHA)))
    cases = [
        [(gid(2, tw * TILE + 90), ALPHA), (gid(2, tw * TILE + 3), ALPHA)],  # tie inside one whole tile
        [(gid(4, tw2 * TILE + 7), ALPHA), (gid(4, ts * TILE + 5), ALPHA)],  # tie: a whole tile and a split tile
        [(gid(1, 0), ALPHA), (gid(0, SHARD - 1), ALPHA)],  # tie across the rank edge
        [(gid(3, 16384), ALPHA), (gid(3, 16383), ALPHA)],  # tie at local ids 16383 / 16384
        [(gid(6, SHARD - 1), ALPHA), (gid(6, (TILES - 1) * TILE), ALPHA)],  # tie in the last tile
        [(V - 1, ALPHA), (0, ALPHA)],  # tie of the two ends of the vocabulary
    ]
    for k in (1, 2, 3, 4):  # near ties of k BF16 units, across ranks and inside a split tile
        cases.append([(gid(5, 1000 + k), ALPHA), (gid(6, 2000 + k), ALPHA + k * ulp)])
        cases.append([(gid(6, ts * TILE + 40 + k), ALPHA + k * ulp), (gid(6, tw * TILE + 60 + k), ALPHA)])
    for i, (r, local) in enumerate([(0, 5), (1, 127), (2, 128), (5, 16383), (4, 16384), (5, 24959), (2, 24960),
                                    (3, SHARD - 1), (2, ts * TILE + 127), (3, ts * TILE),
                                    (5, (TILES - 2) * TILE + 64)]):  # single winners at tile and shard edges
        cases.append([(gid(r, local), ALPHA + 0.5 * i)])
    ids = [g for case in cases for g, _ in case]
    assert len(ids) == len(set(ids)), "every planted id carries one design"
    assert PLANT_REQUEST * Q + len(cases) <= ROWS
    for row, case in enumerate(cases, start=PLANT_REQUEST * Q):
        n = hidden_norm[row].double()
        for g, value in case:
            if g // SHARD == rank:
                shard[g % SHARD] = (value * n / n.square().sum()).to(torch.bfloat16)


class _Inputs:
    """The step inputs of the 64 requests (identical on every rank) and this rank's gauss shard. Read-only for the
    tests: each test derives its own drafts (``matched_drafts``)."""

    def __init__(self, ctx: Tp16Context) -> None:
        dev = ctx.device
        gen = torch.Generator(device=dev).manual_seed(INPUT_SEED)
        self.hidden = torch.randn(R, Q, H, generator=gen, device=dev).to(torch.bfloat16)
        self.residual = torch.randn(R, Q, H, generator=gen, device=dev).to(torch.bfloat16)
        self.gamma = (0.1 * torch.randn(H, generator=gen, device=dev)).to(torch.bfloat16)
        self.residual[ZERO_REQUEST] = (-self.hidden[ZERO_REQUEST].float()).to(torch.bfloat16)  # z = 0: every logit +0
        self.hidden[6] = (self.hidden[6].float() + 4.0).to(torch.bfloat16)  # positive offset rows
        self.hidden[7] = (self.hidden[7].float() + 2.0).to(torch.bfloat16)
        self.draft = torch.randint(0, V, (R, Q), generator=gen, device=dev, dtype=torch.int32)
        self.override = torch.zeros(R, dtype=torch.int32, device=dev)
        every_fifth = len(range(0, R, 5))
        self.override[::5] = torch.randint(1, Q + 1, (every_fifth,), generator=gen, device=dev, dtype=torch.int32)
        shard_gen = torch.Generator(device=dev).manual_seed(WEIGHT_SEED + ctx.rank)
        self.gauss = (torch.randn(SHARD, H, generator=shard_gen, device=dev) * H**-0.5).to(torch.bfloat16)
        self.hidden_norm: torch.Tensor | None = None  # the kernel's rows of the 64 requests (``kernel_rows``)

    def kernel_rows(self, dev: torch.device, rank: int) -> torch.Tensor:
        """The kernel's hidden_norm rows of the 64 requests (computed once; they depend on the rows and gamma only)."""

        if self.hidden_norm is None:
            self.hidden_norm = _kernel_rows(self, dev, rank)
        return self.hidden_norm

    def shard(self, weights: str, dev: torch.device, rank: int) -> torch.Tensor:
        if weights == "gauss":
            return self.gauss
        if weights == "negshift":
            return (self.gauss.float() - 0.02).to(torch.bfloat16)
        shard = self.gauss.clone()
        _plant(shard, rank, self.kernel_rows(dev, rank))
        return shard


def matched_drafts(draft: torch.Tensor, predict: torch.Tensor) -> torch.Tensor:
    """Drafts matching the predictions ([R, 8] by request) for a prefix of request rid % 8 tokens, then one
    mismatch."""

    out = draft.clone()
    for rid in range(out.shape[0]):
        m = rid % Q
        out[rid, 1:1 + m] = predict[rid, :m]
        if m + 1 < Q:
            out[rid, 1 + m] = (predict[rid, m] + 1) % V
    return out


def _full_call(x: _Inputs, wrapper: HeadVerifyDecodeTp8BatchWrapper, tab: _Table, dev: torch.device) -> torch.Tensor:
    """The 64-request call with drafts matching its predictions (one call with the fixed drafts gives them); returns
    those drafts."""

    every = list(range(R))
    tab.place(every, x.hidden, x.residual, x.draft, x.override)
    tab.run(wrapper, ROWS)
    torch.cuda.synchronize(dev)
    draft = matched_drafts(x.draft, tab.predict.view(R, Q))
    tab.place(every, x.hidden, x.residual, draft, x.override)
    tab.run(wrapper, ROWS)
    torch.cuda.synchronize(dev)
    return draft


def _kernel_rows(x: _Inputs, dev: torch.device, rank: int) -> torch.Tensor:
    """The kernel's hidden_norm rows of the 64 requests, which the planted designs need (they do not depend on the LM
    head shard: one call with the gauss shard)."""
    wrapper = HeadVerifyDecodeTp8BatchWrapper()
    tab = _Table(dev)
    try:
        with deadline(STEP_DEADLINE_SECONDS, "HeadVerify TP8 batch kernel rows"):
            wrapper.plan(rank=rank, world_size=WORLD_SIZE, device=dev, norm_gamma=x.gamma, lm_head_shard=x.gauss)
            tab.place(list(range(R)), x.hidden, x.residual, x.draft, x.override)
            tab.run(wrapper, ROWS)
            torch.cuda.synchronize(dev)
        return tab.hidden_norm.clone()
    finally:
        wrapper.close()


@pytest.fixture(scope="module")
def head_inputs(tp16: Tp16Context):
    require_world(tp16, WORLD_SIZE)
    return _Inputs(tp16)


@_gpu_test
@pytest.mark.parametrize("weights", WEIGHT_SETS)
def test_head_verify_q8_tp8_batch_matches_reference(tp16: Tp16Context, head_inputs: _Inputs, weights: str) -> None:
    x, dev, rank = head_inputs, tp16.device, tp16.rank
    label = f"HeadVerify TP8 batch {weights}"
    shard = x.shard(weights, dev, rank)
    order = torch.Generator().manual_seed(ORDER_SEED)
    wrapper = HeadVerifyDecodeTp8BatchWrapper()
    tab = _Table(dev)
    every = list(range(R))
    try:
        with deadline(STEP_DEADLINE_SECONDS, f"{label} plan"):
            wrapper.plan(rank=rank, world_size=WORLD_SIZE, device=dev, norm_gamma=x.gamma, lm_head_shard=shard)
            assert wrapper.max_requests == R and wrapper.world_size == WORLD_SIZE
        with deadline(STEP_DEADLINE_SECONDS, f"{label} B=64"):
            draft = _full_call(x, wrapper, tab, dev)
            ref = _reference_top2(tab.hidden_norm, shard.double(), rank)
            clear = _check_call(f"{label} B=64", tab, every, ref, x.gamma, rank)
            full = tab.by_request(every)
            zero = full[ZERO_REQUEST]
            assert bool((zero["predict"] == 0).all()) and bool((zero["top"] == 0).all()), (
                f"{label}: the all-zero request picks {zero['predict'].tolist()} (top {zero['top'].tolist()}), "
                "not id 0 with a +0 logit")
        for batch in range(MIN_REQUESTS, R + 1):
            rids = torch.randperm(R, generator=order)[:batch].tolist()
            modes = ("eager", "graph") if batch in GRAPH_BATCHES else ("eager",)
            with deadline(STEP_DEADLINE_SECONDS, f"{label} B={batch}"):
                for mode in modes:
                    _check_subset(f"{label} B={batch} {mode}", wrapper, tab, x, draft, rids, mode, ref, full, rank,
                                  dev)
                dist.barrier()
        if rank == 0:
            print(f"{label}: {clear}/{ROWS} rows with a clear maximum; B = 2 .. 64 bitwise equal to the 64-request "
                  "call")
    finally:
        wrapper.close()
        torch.cuda.synchronize(dev)


def _check_subset(tag: str, wrapper: HeadVerifyDecodeTp8BatchWrapper, tab: _Table, x: _Inputs, draft: torch.Tensor,
                  rids: list[int], mode: str, ref: dict, full: dict, rank: int, dev: torch.device) -> None:
    """One call of requests ``rids`` (eager, or a captured graph replayed) against the reference and, bit for bit,
    the 64-request call ``full``."""

    batch = len(rids)
    tab.place(rids, x.hidden, x.residual, draft, x.override)
    if mode == "eager":
        tab.run(wrapper, Q * batch)
    else:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            tab.run(wrapper, Q * batch)
        tab.predict.zero_()
        tab.accept.zero_()
        graph.replay()
    torch.cuda.synchronize(dev)
    _check_call(tag, tab, rids, ref, x.gamma, rank)
    got = tab.by_request(rids)
    for rid in rids:
        for name in ("predict", "top", "hidden_norm", "accept"):
            assert torch.equal(got[rid][name], full[rid][name]), (
                f"{tag}: request {rid} {name} differs from the 64-request call")
    if mode == "graph":
        del graph


@_gpu_test
def test_head_verify_q8_tp8_batch_smaller_plans(tp16: Tp16Context, head_inputs: _Inputs) -> None:
    """Wrappers planned for R = 2, 17, 63 requests (``max_requests``; rows_cap = 8 B): every request of their calls
    (eager and a replayed graph) gets the rows and accept length of the 64-request call bit for bit."""

    x, dev, rank = head_inputs, tp16.device, tp16.rank
    order = torch.Generator().manual_seed(ORDER_SEED + 1)
    full_wrapper, full_tab = HeadVerifyDecodeTp8BatchWrapper(), _Table(dev)
    try:
        with deadline(STEP_DEADLINE_SECONDS, "HeadVerify TP8 batch R=64"):
            full_wrapper.plan(rank=rank, world_size=WORLD_SIZE, device=dev, norm_gamma=x.gamma, lm_head_shard=x.gauss)
            draft = _full_call(x, full_wrapper, full_tab, dev)
            ref = _reference_top2(full_tab.hidden_norm, x.gauss.double(), rank)
            full = full_tab.by_request(list(range(R)))
    finally:
        full_wrapper.close()
        torch.cuda.synchronize(dev)
    for requests, batches in SMALL_PLANS.items():
        wrapper, tab = HeadVerifyDecodeTp8BatchWrapper(), _Table(dev, requests)
        label = f"HeadVerify TP8 batch R={requests}"
        try:
            with deadline(STEP_DEADLINE_SECONDS, f"{label} plan"):
                wrapper.plan(rank=rank, world_size=WORLD_SIZE, device=dev, norm_gamma=x.gamma, lm_head_shard=x.gauss,
                             max_requests=requests)
                assert wrapper.max_requests == requests
            for batch in batches:
                rids = torch.randperm(requests, generator=order)[:batch].tolist()
                with deadline(STEP_DEADLINE_SECONDS, f"{label} B={batch}"):
                    for mode in ("eager", "graph"):
                        _check_subset(f"{label} B={batch} {mode}", wrapper, tab, x, draft, rids, mode, ref, full, rank,
                                      dev)
                    dist.barrier()
        finally:
            wrapper.close()
            torch.cuda.synchronize(dev)
    if rank == 0:
        print(f"HeadVerify TP8 batch: plans of R = {sorted(SMALL_PLANS)} bitwise equal to the 64-request call")


def test_head_verify_q8_tp8_batch_geometry_and_plan_checks() -> None:
    """The build's geometry and the checks plan() makes before any device work (no GPU needed)."""

    assert vocab_shard(WORLD_SIZE) == SHARD and SHARD * WORLD_SIZE == V and max_requests(WORLD_SIZE) == R
    for bad in (1, 2, 4, 16):
        with pytest.raises(ValueError, match="8 ranks"):
            vocab_shard(bad)
        with pytest.raises(ValueError, match="8 ranks"):
            max_requests(bad)
    if not dist.is_initialized():
        with pytest.raises(RuntimeError, match="torch.distributed"):
            HeadVerifyDecodeTp8BatchWrapper().plan(rank=0, world_size=WORLD_SIZE, device="cpu",
                                                   norm_gamma=torch.zeros(H, dtype=torch.bfloat16),
                                                   lm_head_shard=torch.zeros(1, H, dtype=torch.bfloat16))
    else:  # a rank-local problem is agreed before the arena exchange: every rank raises, none waits in it
        dev = torch.device("cuda", torch.cuda.current_device())
        with pytest.raises(RuntimeError, match=r"failed its checks on rank\(s\) .*lm_head_shard must have shape"):
            HeadVerifyDecodeTp8BatchWrapper().plan(rank=dist.get_rank(), world_size=WORLD_SIZE, device=dev,
                                                   norm_gamma=torch.zeros(H, dtype=torch.bfloat16, device=dev),
                                                   lm_head_shard=torch.zeros(8, H, dtype=torch.bfloat16, device=dev))
    wrapper = HeadVerifyDecodeTp8BatchWrapper()
    for name in ("device", "rank", "world_size", "max_requests", "retained_bytes", "arena_bytes"):
        with pytest.raises(RuntimeError, match="planned"):
            getattr(wrapper, name)
    wrapper.close()  # idempotent on an unplanned wrapper
