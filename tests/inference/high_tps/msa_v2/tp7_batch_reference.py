"""Batch golden of the multi-request TP7 stack: per-request goldens gathered through the block tables, the precision
gates and reports, and the page guard.

The gathers read a request's own context out of the paged pools through its block-table row (the K rows of ranks
1..7; the index keys of rank0); the attention golden reads the K pool the same way (``tp7_batch_attn_reference``),
the MoE half is token-wise over the call's N rows (``tp7_batch_moe_reference``). Nothing here calls a kernel under
test.

Precision gates (the single-request stack's, single layer and stack alike: every layer compared on its own inputs):

* attention (``tp7_batch_attn_reference.attention_gate``): the attention rows of each request (its eight rows of
  ``attn_out``) against the staged exact-softmax golden on the kernel's block selection, within ``ATTN_MAX_REL`` on
  the service distribution (K history E4M3(randn x 1.0), the real top-k selection, every history length: 4K, 128K,
  1M and mixed) and within max(``ATTN_MAX_REL``, 1.1 x the item numerics' own distance to the golden) on the stress
  distributions (another K scale, other selection shapes), where the requests beyond ``ATTN_MAX_REL`` are reported;
  the distance to the pure FP64 golden is reported only;
* MoE: every row of ``hidden_states`` and ``output`` within a relative L2 error of ``MOE_MAX_REL`` of the staged
  golden of the MoE half (the kernel's attention rows, expert choice, norm statistic and activations); the distance
  to the golden from the inputs alone is reported only (``tp7_batch_moe_check``).

``ATTN_MAX_REL`` and ``MOE_MAX_REL`` are defined here only; every gate of the stack imports them.

The reference uses the kernel's discrete choices when computing the expected rows. Separately,
``tp7_batch_indexer_check`` requires the selected IDs to match the rounded FP16 keys with lowest-ID tie
breaking and the forced window. It also checks the Q image and the index-key cache updates.
The FP64 projection margin and the agreement of the
expert choice with the exact top-4 are diagnostics.

The page guard checks that a step changes no pool byte outside its own rows (the request's eight K rows, its eight ring
rows and, when the step completes a block, that block's index keys) and no row tensor row at or after N.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import torch

TOKENS_PER_REQUEST = 8
BLOCK_TOKENS = 16
PAGE_BLOCKS = 32
PAGE_TOKENS = PAGE_BLOCKS * BLOCK_TOKENS
INDEX_RING = 32
WORLD = 8

# The single-request stack's precision gates (tests/inference/high_tps/msa_v2/test_ia_moe_q8_dcp8_tp8.py).
ATTN_MAX_REL = 0.03  # attention rows of a request vs the exact-softmax golden (relative L2 over its [8, 7168] rows)
MOE_MAX_REL = 2.0e-3  # relative L2 error of every hidden / output row
FP16_MANTISSA = 10

# Coverage of the precision gates: single-layer windows, two-layer chains, request counts and context cells.
SINGLE_LAYERS = (0, 1, 2, 3, 4, 5, 35, 66, 67)
CHAIN_WINDOWS = ((3, 4), (4, 5), (66, 67))
# Request counts of the 4K cells: both ends and an inner B of every segment (b2_4 .. b33_64), so every attention policy
# form of every segment is gated (test_tp7_batch_attn_layout probes the forms of each segment copy); the 128K edge
# cells take EDGE_BATCHES.
BATCHES = (2, 3, 4, 5, 8, 9, 12, 16, 17, 24, 32, 33, 48, 64)
EDGE_BATCHES = (2, 3, 8, 9, 17, 33, 64)
EDGE_128K = (131068, 131080)  # pasts around the long-history threshold (131072 = 8192 blocks)
CELL_SEED = 1701
# The coverage groups beyond the default cells (each on fewer windows): every other B of 2 .. 64 at the 4K tier, more B
# at the 128K edge, B requests of 1M history, and one 1M request among 4K requests in the three widest segments.
COVERAGE_4K_WINDOWS = ((3, 35), ((66, 67),))
COVERAGE_LONG_WINDOWS = ((35,), ())
COVERAGE_128K_BATCHES = (5, 8, 9, 16, 17, 32, 33, 64)
COVERAGE_1M_BATCHES = (5, 16, 17, 32, 33, 64)
MIXED_1M_SHORT = (15, 31, 63)  # 4K requests beside one 1M request (B = 16, 32, 64)
# The cell groups of the acceptance run, in run order (``--cells`` of tp7_batch_validation takes these names or cell
# labels).
ACCEPTANCE_GROUPS = ("default", "cov4k", "cov128k", "cov1m", "mixed1m")


# ============================================================================================ gather
def block_slots(table: torch.Tensor, rid: int, blocks: int) -> torch.Tensor:
    """Pool block slots (int64 [blocks]) of logical blocks 0 .. blocks - 1 of request ``rid``: page * 32 + b % 32."""

    b = torch.arange(blocks, device=table.device)
    pages = table[rid, b // PAGE_BLOCKS].long()
    if bool((pages < 0).any()):
        raise IndexError(f"request {rid}: a block below {blocks} has no page")
    return pages * PAGE_BLOCKS + b % PAGE_BLOCKS


def gather_k_rows(pool_k: torch.Tensor, table: torch.Tensor, rid: int, rows: int) -> torch.Tensor:
    """uint8 [rows, 256]: the K rows of positions 0 .. rows - 1 of request ``rid`` (K pool [512 S, 1, 256])."""

    blocks = -(-rows // BLOCK_TOKENS)
    slots = block_slots(table.to(pool_k.device), rid, blocks)
    rows_idx = (slots[:, None] * BLOCK_TOKENS + torch.arange(BLOCK_TOKENS, device=pool_k.device)).reshape(-1)[:rows]
    return pool_k.reshape(-1, pool_k.shape[-1])[rows_idx]


def gather_index_keys(pool_ki: torch.Tensor, pool_ki_scales: torch.Tensor, table: torch.Tensor, rid: int,
                      blocks: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(codes [blocks, 4, 64], scales [blocks, 4, 8]) of request ``rid`` in logical block order."""

    slots = block_slots(table.to(pool_ki.device), rid, blocks)
    return pool_ki[slots], pool_ki_scales[slots]


# ============================================================================================ kernel images
def decode_selection_records(records: torch.Tensor) -> list[torch.Tensor]:
    """Ascending global block ids of every token from its selection records (int32 [N, 23, 4]: record 0 = per-owner
    counts in the bytes of words 0..1, count | visible << 8 in word 2; records 1..22 = six u16 local slots each, sorted
    by (owner, slot); block id = slot * 8 + owner)."""

    rec = records.to("cpu", torch.int64) & 0xFFFFFFFF
    out = []
    for t in range(rec.shape[0]):
        counts = [int((rec[t, 0, w] >> (8 * r)) & 0xFF) for w in (0, 1) for r in range(4)]
        words = rec[t, 1:, :3].reshape(-1)
        slots = torch.stack([words & 0xFFFF, words >> 16], -1).reshape(-1)
        ids, at = [], 0
        for owner, n in enumerate(counts):
            ids += [int(s) * WORLD + owner for s in slots[at:at + n]]
            at += n
        if at != int(rec[t, 0, 2] & 0xFF):
            raise ValueError(f"token {t}: the owner counts sum to {at}, the record says {int(rec[t, 0, 2] & 0xFF)}")
        out.append(torch.tensor(sorted(ids), dtype=torch.long))
    return out


# ============================================================================================ goldens
def moe_golden_rows(attn_out: torch.Tensor, residual: torch.Tensor, weights: dict, kind: str,
                    route_ids: torch.Tensor, reduce=None, substitutes: Mapping[str, torch.Tensor] | None = None) -> dict:
    """The MoE half's golden on the kernel's attention rows (``tp7_batch_moe_reference.moe_golden``, collective
    through ``reduce``) with the kernel's expert choice of every row and, as the single-request stack's check does, the
    kernel's own norm statistic and activations (``substitutes``: rs, h, a_s read from the layer's MoE arena);
    ``route_ids_exact`` = the golden's own top-4."""

    from tests.inference.high_tps.msa_v2 import tp7_batch_moe_reference as moe_ref

    kernel = {**(substitutes or {}), "route_ids": route_ids}
    g = moe_ref.moe_golden(attn_out, residual, weights, kind, kernel=kernel, reduce=reduce)
    g["route_ids_exact"] = g["route_ids_c"]
    return g


# ============================================================================================ gates and reports
def rel_l2_rows(got: torch.Tensor, want: torch.Tensor) -> torch.Tensor:
    """Relative L2 error (FP64 [rows]) of every row."""

    g, w = got.double(), want.double()
    return (g - w).norm(dim=-1) / w.norm(dim=-1).clamp_min(1e-30)


def rel_l2_requests(got: torch.Tensor, want: torch.Tensor, n_requests: int) -> torch.Tensor:
    """Relative L2 error (FP64 [B]) of every request's eight rows."""

    g = got[:TOKENS_PER_REQUEST * n_requests].double().reshape(n_requests, -1)
    w = want[:TOKENS_PER_REQUEST * n_requests].double().reshape(n_requests, -1)
    return (g - w).norm(dim=-1) / w.norm(dim=-1).clamp_min(1e-30)


@dataclass
class PrecisionReport:
    """The precision gates of one layer of one call (on one rank) and the reported statistics."""

    layer: int
    failures: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.failures

    def to_json(self) -> dict:
        return {"layer": self.layer, "ok": self.ok, "failures": self.failures[:16], "stats": self.stats}


def moe_gate(rep: PrecisionReport, outputs: Mapping[str, torch.Tensor], golden: dict, n_tokens: int) -> None:
    """Every hidden_states / output row within MOE_MAX_REL of the MoE golden; the expert-choice agreement reported."""

    for key in ("hidden_states", "output"):
        got = outputs[key][:n_tokens]
        if not bool(torch.isfinite(got.float()).all()):
            rep.failures.append(f"{key} is not finite")
        rel = rel_l2_rows(got, golden[key])
        rep.stats[f"{key}_rel_l2_max"] = float(rel.max())
        bad = (rel > MOE_MAX_REL).nonzero().flatten().tolist()
        if bad:
            rep.failures.append(f"{key}: rows {bad[:8]} beyond rel L2 {MOE_MAX_REL} (max {float(rel.max()):.2e})")
    kernel = outputs["route_ids"][:n_tokens].long().sort(-1).values
    exact = golden["route_ids_exact"].long().sort(-1).values.to(kernel.device)
    rep.stats["route_rows_equal_exact"] = float((kernel == exact).all(-1).double().mean())


def fp16_ulp(v: torch.Tensor) -> torch.Tensor:
    """FP64 ulp of FP16 at |v| (normal range; the subnormal step 2^-24 below 2^-14)."""

    base = v.double().abs().clamp_min(2.0 ** -14)
    return torch.exp2(torch.floor(torch.log2(base)) - FP16_MANTISSA)


def score_error_stats(got: torch.Tensor, exact: torch.Tensor) -> dict:
    """Distribution of the kernel's FP16 index scores against the exact FP64 scores (same shape [rows, blocks]): the
    error in FP16 ulps of the exact value and relative to the row's largest |score| (report only)."""

    g, e = got.double(), exact.double()
    finite = torch.isfinite(g)
    err = (g - e).abs()
    u = (err / fp16_ulp(e))[finite]
    rel = (err / e.abs().amax(-1, keepdim=True).clamp_min(1e-30))[finite]
    out = {"elements": int(exact.numel()), "finite": int(finite.sum())}
    if not u.numel():
        return out
    q = torch.tensor([0.5, 0.99, 0.999], dtype=torch.float64)
    sample = torch.arange(0, u.numel(), max(1, u.numel() >> 24))  # torch.quantile takes at most 2^24 elements
    uq, rq = torch.quantile(u[sample], q).tolist(), torch.quantile(rel[sample], q).tolist()
    out.update(ulp_p50=uq[0], ulp_p99=uq[1], ulp_p999=uq[2], ulp_max=float(u.max()), rel_p50=rq[0], rel_p99=rq[1],
               rel_max=float(rel.max()), frac_gt_1ulp=float((u > 1).double().mean()))
    return out


def selection_agreement(kernel_ids: Sequence[torch.Tensor], exact_ids: Sequence[torch.Tensor]) -> dict:
    """Agreement of the kernel's block selection with the exact top-k (report only): tokens with the same set and
    the mean overlap fraction."""

    same, overlap = 0, 0.0
    for k, e in zip(kernel_ids, exact_ids):
        ks, es = set(k.tolist()), set(e.tolist())
        same += ks == es
        overlap += len(ks & es) / max(len(es), 1)
    return {"tokens": len(exact_ids), "tokens_equal": same, "mean_overlap": overlap / max(len(exact_ids), 1)}


# ============================================================================================ page / row guard
@dataclass
class StepWrites:
    """What one step may write in this rank's pools of a layer."""

    k_rows: torch.Tensor  # int64 pool rows (ranks 1..7)
    ring_rows: list[tuple[int, int]]  # (req_id, ring slot) (rank0)
    ki_slots: torch.Tensor  # int64 pool block slots of the completed blocks (rank0)


def step_writes(table: torch.Tensor, slots: Sequence[tuple[int, int]]) -> StepWrites:
    k_rows, ring, ki = [], [], []
    for rid, past in slots:
        rid, past = int(rid), int(past)
        for j in range(TOKENS_PER_REQUEST):
            pos = past + j
            page = int(table[rid, pos // PAGE_TOKENS])
            k_rows.append((page * PAGE_BLOCKS + (pos // BLOCK_TOKENS) % PAGE_BLOCKS) * BLOCK_TOKENS + pos % BLOCK_TOKENS)
            ring.append((rid, pos & (INDEX_RING - 1)))
        if past % BLOCK_TOKENS >= TOKENS_PER_REQUEST:
            blk = past // BLOCK_TOKENS
            ki.append(int(table[rid, blk // PAGE_BLOCKS]) * PAGE_BLOCKS + blk % PAGE_BLOCKS)
    return StepWrites(torch.tensor(k_rows, dtype=torch.long), ring, torch.tensor(ki, dtype=torch.long))


def page_guard(before: Mapping[str, torch.Tensor | None], after: Mapping[str, torch.Tensor | None],
               writes: StepWrites) -> list[str]:
    """Pool bytes changed outside the step's own rows (one layer, this rank)."""

    out = []
    if before.get("cache") is not None:
        changed = (before["cache"] != after["cache"]).reshape(before["cache"].shape[0], -1).any(1)
        changed[writes.k_rows.to(changed.device)] = False
        if bool(changed.any()):
            out.append(f"K pool rows {changed.nonzero().flatten()[:8].tolist()} changed outside the step's rows")
    if before.get("pool_ki") is not None:
        for key in ("pool_ki", "pool_ki_scales"):
            changed = (before[key] != after[key]).reshape(before[key].shape[0], -1).any(1)
            if writes.ki_slots.numel():
                changed[writes.ki_slots.to(changed.device)] = False
            if bool(changed.any()):
                out.append(f"{key} slots {changed.nonzero().flatten()[:8].tolist()} changed outside the completed "
                           f"blocks")
        ring_changed = (before["idx_tail"].view(torch.int16) != after["idx_tail"].view(torch.int16)).any(-1)
        for rid, s in writes.ring_rows:
            ring_changed[rid, s] = False
        if bool(ring_changed.any()):
            out.append(f"ring rows {ring_changed.nonzero()[:8].tolist()} changed outside the step's rows")
    return out


def rows_guard(before: Mapping[str, torch.Tensor], after: Mapping[str, torch.Tensor], n_tokens: int) -> list[str]:
    """Row tensors must keep every row at and after N."""

    return [f"{k} rows >= {n_tokens} changed" for k, t in before.items()
            if not torch.equal(t[n_tokens:], after[k][n_tokens:])]


# ============================================================================================ coverage
def _edge_128k(b: int) -> list[int]:
    lo, hi = EDGE_128K
    return [lo + (i * 5) % (hi - lo + 1) for i in range(b)]


def precision_cells(seed: int = CELL_SEED) -> list[tuple[str, list[int]]]:
    """The default context cells of the precision gates: every B of BATCHES at the 4K tier (past mod 16 random, the
    compression and page-crossing cases forced), every B of EDGE_BATCHES at the 128K edge, 2 x 1M and 1M + 7 short
    requests."""

    from tests.inference.high_tps.msa_v2.tp7_batch_fixtures import (
        make_pasts,
        mixed_pasts,
    )

    cells = []
    for b in BATCHES:
        cells.append((f"B{b}@4K", make_pasts(4096, b, seed=seed + b)))
    for b in EDGE_BATCHES:
        cells.append((f"B{b}@128Kedge", _edge_128k(b)))
    cells.append(("2x1M", make_pasts(1 << 20, 2, seed=seed + 101, forced=False)))
    cells.append(("1Mx1+4Kx7", mixed_pasts([(1, 1 << 20), (7, 4096)], seed=seed + 202)))
    return cells


@dataclass(frozen=True)
class CellGroup:
    """Precision cells gated on the same windows (single layers and two-layer chains)."""

    name: str
    cells: tuple[tuple[str, tuple[int, ...]], ...]
    single_layers: tuple[int, ...]
    chain_windows: tuple[tuple[int, int], ...]


def cell_groups(seed: int = CELL_SEED) -> list[CellGroup]:
    """Every precision cell of the stack, by group (ACCEPTANCE_GROUPS order); labels are unique over the groups. The
    default group runs on every window, the coverage groups on fewer: cov4k every B of 2 .. 64 at the 4K tier not in
    BATCHES (the cell rule of the default 4K cells), cov128k the 128K-edge B of COVERAGE_128K_BATCHES not in
    EDGE_BATCHES, cov1m B requests of 1M history, mixed1m one 1M request among 15, 31 or 63 4K requests."""

    from tests.inference.high_tps.msa_v2.tp7_batch_fixtures import (
        MAX_REQUESTS,
        make_pasts,
        mixed_pasts,
    )

    def frozen(cells):
        return tuple((label, tuple(pasts)) for label, pasts in cells)

    singles_4k, chains_4k = COVERAGE_4K_WINDOWS
    singles_long, chains_long = COVERAGE_LONG_WINDOWS
    cov4k = [(f"B{b}@4K", make_pasts(4096, b, seed=seed + b)) for b in range(2, MAX_REQUESTS + 1) if b not in BATCHES]
    cov128k = [(f"B{b}@128Kedge", _edge_128k(b)) for b in COVERAGE_128K_BATCHES if b not in EDGE_BATCHES]
    cov1m = [(f"B{b}@1M", make_pasts(1 << 20, b, seed=seed + 101 + b, forced=False)) for b in COVERAGE_1M_BATCHES]
    mixed = [(f"1Mx1+4Kx{k}", mixed_pasts([(1, 1 << 20), (k, 4096)], seed=seed + 303 + k)) for k in MIXED_1M_SHORT]
    return [
        CellGroup("default", frozen(precision_cells(seed)), SINGLE_LAYERS, CHAIN_WINDOWS),
        CellGroup("cov4k", frozen(cov4k), singles_4k, chains_4k),
        CellGroup("cov128k", frozen(cov128k), singles_long, chains_long),
        CellGroup("cov1m", frozen(cov1m), singles_long, chains_long),
        CellGroup("mixed1m", frozen(mixed), singles_long, chains_long),
    ]


def select_cells(names: str, seed: int = CELL_SEED) -> list[tuple[CellGroup, list[tuple[str, list[int]]]]]:
    """The cells of a comma list of group names and cell labels, by group in ACCEPTANCE_GROUPS order (a group name
    selects all its cells; a label one cell, on its group's windows). Raises ValueError on an unknown name or an
    empty selection."""

    wanted = [n for n in (s.strip() for s in names.split(",")) if n]
    if not wanted:
        raise ValueError("no precision cells selected")
    groups = cell_groups(seed)
    known = {g.name for g in groups} | {label for g in groups for label, _ in g.cells}
    unknown = [n for n in wanted if n not in known]
    if unknown:
        raise ValueError(f"unknown precision cell groups or labels {unknown}; groups: {[g.name for g in groups]}")
    out = []
    for g in groups:
        cells = [(label, list(p)) for label, p in g.cells if g.name in wanted or label in wanted]
        if cells:
            out.append((g, cells))
    return out


__all__ = [
    "ACCEPTANCE_GROUPS",
    "ATTN_MAX_REL",
    "BATCHES",
    "CELL_SEED",
    "CHAIN_WINDOWS",
    "COVERAGE_128K_BATCHES",
    "COVERAGE_1M_BATCHES",
    "EDGE_128K",
    "EDGE_BATCHES",
    "MIXED_1M_SHORT",
    "MOE_MAX_REL",
    "SINGLE_LAYERS",
    "CellGroup",
    "PrecisionReport",
    "StepWrites",
    "block_slots",
    "cell_groups",
    "decode_selection_records",
    "fp16_ulp",
    "gather_index_keys",
    "gather_k_rows",
    "moe_gate",
    "moe_golden_rows",
    "page_guard",
    "precision_cells",
    "rel_l2_requests",
    "rel_l2_rows",
    "rows_guard",
    "score_error_stats",
    "select_cells",
    "selection_agreement",
    "step_writes",
]
