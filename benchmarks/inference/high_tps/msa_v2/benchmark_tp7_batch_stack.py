"""Stack-only step time of the TP7 decode layer stack (8 GPUs of one node, one process per GPU).

``--path single`` drives the single-request stack (``IaMoeStackAttentionTp7Wrapper``) on synthetic weights with a legal
random prefix (no prefill), at the given histories (``--contexts``, or the one-request cell of ``--grid 4k-all``).
``--path paged`` drives the single-request stack on the multi-request stack's paged pools
(``IaMoeStackTp7PagedWrapper``, its MoE pages adopted from a multi-request plan of the same layers) at the same histories: one request per history with permuted block tables and a legal random prefix written into
its pages (``--ki-mode``).
``--path batch`` drives the multi-request stack (``IaMoeStackTp7BatchWrapper``) over the cells of a named grid: a cell
is a list of per-request histories (B requests of eight rows), every cell of a run fits one plan and shares its pools, and
each cell gets its own resident ids, permuted block tables and a legal random prefix written straight into its pages
(``--ki-mode``: how rank0's index keys are made).

Per history or cell the whole ``run()`` of the stack is captured into one CUDA graph; a measurement is ``--warmup``
replays, then ``--iters`` timed replays (CUDA events, median per rank, max over the eight ranks); each arm's value in a
round is the SECOND of two consecutive measurements. With ``--pair`` two graphs of the same plan are timed in
alternating order (round r: A, B for even r, B, A for odd r) for at least three rounds: the ratio A / B is the A/A of
the timing method, the outputs after the two arms are compared bitwise (batch: arm A reads request-table parity 0, arm B
parity 1, both written from the same batch). Reports per history or cell: per-arm medians, CV over rounds, the ratio,
graph == eager (``--eager-check``), distinct experts of the last layer (D) and whether other processes held a GPU
before the first or after any history or cell; such a run (or one whose GPU process list is unavailable) is not a
formal measurement and reports status INVALID instead of PASS. The multi-request stack rounds the FP32 checkpoint gate to BF16
(``Tp7MoeWeights`` of the synthetic weights). Routed layers use ``--bias-scale`` times the seeded router bias (0,
the default: independent routing).

Grids (``--grid``): B requests at tier T have histories T - 8 - u_b with distinct random u_b in [0, 511].

- 4k-all, 68 layers (dense-FFN layers 0..3): B = 1 .. 64 at 4K; B = 1 is the single-request path.
- 128k, 68 layers: 8, 32 and 24 requests at 128K; with ``--alias-history N`` the 32 requests share their history pages
  (each keeps its last N pages private), the 24 requests are the unshared cell next to it.
- long-context, 68 layers: 2 x 1M, 4 x 512K, and 1 x 1M + 7 x 4K.
- anchors-16-layers, 16-layer anchor cells (dense-FFN layer 0): B in {2, 5, 8, 9, 16, 17, 32, 33, 48, 49, 64} at 4K,
  8 and 32 at 128K, 2 x 1M, 4 x 512K, 12 x 256K, and 1 x 1M + 7 x 4K.
- spread-4k, spread-128k, 68 layers: B in {2, 3, 4, 8, 9, 16, 17, 32, 33, 48, 49, 64}, request b at history P + 37 b,
  P = 4K or 128K; the 128K cells are aliasable (B >= 32 holds more history than the HBM of 68 layers next to the
  weights).

``--dry-run`` prints the cells and, for batch, the plan geometry and the pool bytes of a rank, without CUDA.

    torchrun --standalone --nproc-per-node=8 -m benchmarks.inference.high_tps.msa_v2.benchmark_tp7_batch_stack \\
        --path single --contexts 1024,524288,1048576 --pair --rounds 3 --eager-check --out result.json
    torchrun --standalone --nproc-per-node=8 -m benchmarks.inference.high_tps.msa_v2.benchmark_tp7_batch_stack \\
        --path paged --contexts 4088 --pair --rounds 3 --eager-check --out paged.json
    torchrun --standalone --nproc-per-node=8 -m benchmarks.inference.high_tps.msa_v2.benchmark_tp7_batch_stack \\
        --path batch --grid 4k-all --batches 2,5,8,9,16,17,32,33,48,49,64 --pair --rounds 3 --eager-check \\
        --out step_time.json
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import statistics
import time
import zlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import torch
import torch.distributed as dist

from inference.high_tps.msa_v2.runtime.config import EngineConfig, ModelConfig
from inference.high_tps.msa_v2.runtime.rope import rope_table
from inference.high_tps.msa_v2.runtime.state import allocate_state
from inference.high_tps.msa_v2.runtime.weights import StackLayerArgs
from inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7 import IaMoeStackAttentionTp7Wrapper
from inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7.interface import TOP_EXPERTS
from inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_batch.interface import (
    MAX_REQUESTS,
    MIN_REQUESTS,
    MOE_ALL_PLAN_TENSORS,
    TOKENS_PER_REQUEST,
    BatchRequests,
    IaMoeStackTp7BatchWrapper,
    allocate_paged_caches,
    index_key_capacity_for,
    pool_shapes,
)
from inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_paged import (
    IaMoeStackTp7PagedWrapper,
    validate_request,
    write_request,
)
from tests.inference.high_tps.msa_v2.runtime_reference import SyntheticWeights
from tests.inference.high_tps.msa_v2.tp7_batch_fixtures import (
    KI_MODES,
    BatchLayers,
    Bias0Layers,
    BlockTables,
    Tp7MoeWeights,
    PagedBatch,
    Watchdog,
    agree_all,
    distinct_experts,
    fill_single_prefix,
    fill_paged_prefix,
    geomean,
    make_batch,
    mixed_pasts,
    pages_of,
    write_batch,
)
from tests.inference.high_tps.msa_v2.tp7_paged_validation import AttentionLayers

logger = logging.getLogger("benchmark_tp7_batch_stack")
WORLD = 8
REPLAY_DEADLINE_S = 30.0
INPUT_SEED = 9701
DEFAULT_CONTEXTS = "1024,524288,1048576"
DEFAULT_LAYERS, DEFAULT_DENSE = 68, 4
TIER_4K, TIER_128K, TIER_256K, TIER_512K, TIER_1M = 4096, 131072, 262144, 524288, 1048576
ANCHOR_BATCHES = (2, 5, 8, 9, 16, 17, 32, 33, 48, 49, 64)
SPREAD_BATCHES = (2, 3, 4, 8, 9, 16, 17, 32, 33, 48, 49, 64)  # the request counts of the spread grids
SPREAD = 37  # their histories: request b at P + 37 b
SPARE_PAGES = 3  # pool pages beyond the largest cell's, so a cell's permuted page ids do not cover the whole pool
MIN_PRIVATE_PAGES = 2  # the eight rows a step appends span up to two pages, which no other request may hold
INDEX_PREFIX_TENSORS = ("idx_k_gamma", "idx_compress_query")  # what a real-mode prefix needs of rank0's weights
PAGED_REQUESTS = 4  # resident ids of the paged path's plans (one request per history)


def tier_name(tier: int) -> str:
    for unit, suffix in ((1 << 20, "M"), (1 << 10, "K")):
        if tier % unit == 0:
            return f"{tier // unit}{suffix}"
    return str(tier)


@dataclass(frozen=True)
class Cell:
    """One timed batch: ``groups`` = (requests, context tier) in slot order; only ``aliasable`` cells take
    ``--alias-history``; ``spread`` > 0: one group whose request b has history tier + spread x b (the spread grids'
    cells) instead of the random draw below the tier."""

    groups: tuple[tuple[int, int], ...]
    aliasable: bool = False
    spread: int = 0

    @property
    def batch(self) -> int:
        return sum(count for count, _ in self.groups)

    @property
    def label(self) -> str:
        base = "+".join(f"{count}x{tier_name(tier)}" for count, tier in self.groups)
        return f"{base}+{self.spread}b" if self.spread else base

    @property
    def seed(self) -> int:
        """Derived from the label: a cell draws the same histories, ids and tables in every grid and every run."""
        return zlib.crc32(self.label.encode())

    def pasts(self) -> list[int]:
        if self.spread:
            ((count, tier),) = self.groups
            return [tier + self.spread * b for b in range(count)]
        return mixed_pasts(self.groups, seed=self.seed, forced=False)


def uniform(count: int, tier: int, aliasable: bool = False) -> Cell:
    return Cell(((count, tier),), aliasable)


@dataclass(frozen=True)
class Grid:
    layers: int
    dense: int  # dense-FFN layers 0 .. dense - 1
    description: str
    cells: tuple[Cell, ...]


MIXED_1M_4K = Cell(((1, TIER_1M), (7, TIER_4K)))
GRIDS = {
    "4k-all": Grid(68, 4, "B = 1 .. 64 at 4K, B = 1 on --path single",
                   tuple(uniform(b, TIER_4K) for b in range(1, MAX_REQUESTS + 1))),
    "128k": Grid(68, 4, "8, 32 (aliasable) and 24 at 128K",
                 (uniform(8, TIER_128K), uniform(32, TIER_128K, aliasable=True), uniform(24, TIER_128K))),
    "long-context": Grid(68, 4, "2 x 1M, 4 x 512K, 1 x 1M + 7 x 4K",
                         (uniform(2, TIER_1M), uniform(4, TIER_512K), MIXED_1M_4K)),
    "spread-4k": Grid(68, 4, "P = 4K: request b at P + 37 b",
                      tuple(Cell(((b, TIER_4K),), spread=SPREAD) for b in SPREAD_BATCHES)),
    "spread-128k": Grid(68, 4, "P = 128K: request b at P + 37 b (aliasable: B >= 32 exceeds the HBM of 68 layers "
                               "unaliased)",
                        tuple(Cell(((b, TIER_128K),), aliasable=True, spread=SPREAD) for b in SPREAD_BATCHES)),
    "anchors-16-layers": Grid(16, 1, "16-layer anchor cells",
                              (*(uniform(b, TIER_4K) for b in ANCHOR_BATCHES), uniform(8, TIER_128K),
                               uniform(32, TIER_128K), uniform(2, TIER_1M), uniform(4, TIER_512K),
                               uniform(12, TIER_256K), MIXED_1M_4K)),
}


def int_list(text: str) -> list[int]:
    return [int(x) for x in text.split(",") if x]


def parse() -> tuple[argparse.Namespace, list[Cell]]:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--path", choices=("single", "paged", "batch"), default="single",
                    help="single: the single-request stack; paged: the single-request stack on the paged pools; "
                         "batch: the multi-request stack (needs --grid)")
    ap.add_argument("--contexts",
                    help=f"single-request histories (committed rows before the step), default {DEFAULT_CONTEXTS}")
    ap.add_argument("--grid", choices=tuple(GRIDS),
                    help="; ".join(f"{name}: {g.description} ({g.layers} layers, dense {g.dense})"
                                   for name, g in GRIDS.items()))
    ap.add_argument("--batches", type=int_list, help="only the grid's cells of these B")
    ap.add_argument("--layers", type=int, help=f"default: the grid's ({DEFAULT_LAYERS} without a grid)")
    ap.add_argument("--dense", type=int,
                    help=f"dense-FFN layers 0 .. dense - 1, default: the grid's ({DEFAULT_DENSE} without a grid)")
    ap.add_argument("--bias-scale", type=float, default=0.0)
    ap.add_argument("--ki-mode", choices=KI_MODES, default="real",
                    help="paged, batch: rank0's index keys of the prefix")
    ap.add_argument("--alias-history", type=int, default=0, metavar="N",
                    help="batch, aliasable cells: every request keeps its last N pages private and maps its earlier "
                         "pages onto one shared set of history pages (0: no sharing)")
    ap.add_argument("--segmented", action=argparse.BooleanOptionalAction, default=True,
                    help="batch: launch the kernel instances of each cell's request-count segment (one graph per cell; "
                         "default); --no-segmented: the whole-range reference instances")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--pair", action="store_true", help="two graphs, alternating order (A/A of the method)")
    ap.add_argument("--eager-check", action="store_true", help="graph replay == eager call, bitwise")
    ap.add_argument("--dry-run", action="store_true", help="print the cells and the batch plan geometry; no CUDA")
    ap.add_argument("--out", type=Path, help="result JSON, never overwritten (required unless --dry-run)")
    a = ap.parse_args()
    if a.rounds < 3 and a.pair:
        ap.error("--pair needs at least 3 rounds")
    if a.out is None and not a.dry_run:
        ap.error("--out is required")
    grid = GRIDS.get(a.grid)
    if a.layers is None:
        a.layers = grid.layers if grid else DEFAULT_LAYERS
    if a.dense is None:
        a.dense = grid.dense if grid else DEFAULT_DENSE
    if a.alias_history and a.alias_history < MIN_PRIVATE_PAGES:
        ap.error(f"--alias-history must be 0 or at least {MIN_PRIVATE_PAGES}")
    if grid is None:
        if a.path == "batch":
            ap.error("--path batch needs --grid")
        if a.batches is not None or a.alias_history:
            ap.error("--batches and --alias-history select and shape the cells of a --grid")
        a.contexts = a.contexts or DEFAULT_CONTEXTS
        return a, []
    if a.contexts is not None:
        ap.error("--contexts and --grid are exclusive")
    cells = [c for c in grid.cells if (c.batch < MIN_REQUESTS) == (a.path != "batch")]
    if a.batches is not None:
        missing = sorted(set(a.batches) - {c.batch for c in cells})
        if missing:
            ap.error(f"grid {a.grid} has no --path {a.path} cell of B in {missing}")
        cells = [c for c in cells if c.batch in a.batches]
    if not cells:
        ap.error(f"grid {a.grid} has no cell for --path {a.path}")
    if a.alias_history and not any(c.aliasable for c in cells):
        ap.error("--alias-history needs an aliasable cell (grid 128k, path batch)")
    return a, cells


# ------------------------------------------------------------------------------------- cells and plan geometry
def private_pages(cell: Cell, alias_history: int) -> int:
    return alias_history if cell.aliasable else 0


def cell_pages(pasts: Sequence[int], private: int) -> int:
    """Pool pages of a cell: every request's own pages, or with ``private`` > 0 one shared history run plus every
    request's last ``private`` pages."""
    counts = [pages_of(p) for p in pasts]
    if not private:
        return sum(counts)
    return max(max(counts) - private, 0) + sum(min(n, private) for n in counts)


def cell_summary(cell: Cell, private: int) -> dict:
    pasts = cell.pasts()
    return {"label": cell.label, "B": cell.batch, "n_tokens": TOKENS_PER_REQUEST * cell.batch, "sum_past": sum(pasts),
            "max_past": max(pasts), "alias_history": private, "pages": cell_pages(pasts, private),
            "index_key_words": index_key_capacity_for(pasts)}


def plan_geometry(cells: Sequence[Cell], alias_history: int) -> dict[str, int]:
    """The batch plan every cell of a run fits (the ``plan()`` geometry keywords). Resident ids are drawn below twice
    the batch (``make_batch``'s rule), so a cell's slot order differs from its id order."""
    pasts = [c.pasts() for c in cells]
    b_max = max(c.batch for c in cells)
    return {"batch_capacity": b_max, "max_requests": max(2 * b_max, b_max + 3),
            "max_context": max(max(p) for p in pasts),
            "pool_pages": SPARE_PAGES + max(cell_pages(p, private_pages(c, alias_history))
                                            for c, p in zip(cells, pasts)),
            "index_key_capacity": max(index_key_capacity_for(p) for p in pasts)}


def pool_bytes_per_rank(geometry: dict[str, int], layers: int) -> dict[str, int]:
    """Bytes of the pools of ``allocate_paged_caches``: rank0's index-key pools and rings, the K pool of each of the
    ranks 1..7."""
    size = {name: math.prod(shape) for name, shape in pool_shapes(geometry["pool_pages"],
                                                                  geometry["max_requests"]).items()}
    return {"rank0": layers * (size["pool_ki"] + size["pool_ki_scales"] + torch.bfloat16.itemsize * size["idx_tail"]),
            "ranks_1_7": layers * size["cache"]}


def make_cell_batch(cell: Cell, pasts: list[int], private: int, geometry: dict[str, int]) -> PagedBatch:
    """The cell's batch over the plan's pools: ``make_batch``'s resident ids and permuted block tables. With
    ``private`` > 0 every request keeps its last ``private`` logical pages to itself and maps its earlier logical page
    i onto page i of one shared, permuted history run, so the history of one request serves the whole batch."""
    batch = make_batch(pasts, seed=cell.seed, max_requests=geometry["max_requests"],
                       max_context=geometry["max_context"], pool_pages=None if private else geometry["pool_pages"])
    if not private:
        return batch
    tables = BlockTables(batch.max_requests, batch.max_context, geometry["pool_pages"])
    counts = [pages_of(p) for p in pasts]
    free = torch.randperm(geometry["pool_pages"], generator=torch.Generator().manual_seed(cell.seed)).to(torch.int32)
    shared = max(max(counts) - private, 0)
    history, at = free[:shared], shared
    for rid, count in zip(batch.req_ids, counts):
        own = min(count, private)
        tables.table[rid, :count] = torch.cat([history[:count - own], free[at:at + own]])
        at += own
    return PagedBatch(batch.pasts, batch.req_ids, tables, batch.max_requests, batch.max_context)


def single_contexts(args: argparse.Namespace, cells: Sequence[Cell]) -> list[int]:
    if cells:
        return [c.pasts()[0] for c in cells]
    return int_list(args.contexts)


def dry_run(args: argparse.Namespace, cells: Sequence[Cell]) -> list[dict]:
    """What a run would time, as JSON lines: the run (batch: with its plan geometry and pool bytes), then every cell."""
    head = {"path": args.path, "grid": args.grid, "layers": args.layers, "dense": args.dense}
    if args.path != "batch":
        return [{**head, "contexts": single_contexts(args, cells)}]
    geometry = plan_geometry(cells, args.alias_history)
    pool_bytes = pool_bytes_per_rank(geometry, args.layers)
    head.update(ki_mode=args.ki_mode, alias_history=args.alias_history, segmented=args.segmented, geometry=geometry,
                pool_bytes_per_rank=pool_bytes,
                pool_gib_per_rank={k: round(v / (1 << 30), 2) for k, v in pool_bytes.items()})
    return [head, *(cell_summary(c, private_pages(c, args.alias_history)) for c in cells)]


# ------------------------------------------------------------------------------------- timing (both paths)
def measure(graph: torch.cuda.CUDAGraph, args: argparse.Namespace, wd: Watchdog) -> float:
    with wd.bounded(REPLAY_DEADLINE_S, "warmup"):
        for _ in range(args.warmup):
            graph.replay()
    dist.barrier()
    times = []
    for _ in range(args.iters):
        st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        with wd.bounded(REPLAY_DEADLINE_S, "timed replay"):
            st.record()
            graph.replay()
            en.record()
        times.append(st.elapsed_time(en))
    rows = [None] * WORLD
    dist.all_gather_object(rows, statistics.median(times))
    return max(rows)


def second_of_two(graph: torch.cuda.CUDAGraph, args: argparse.Namespace, wd: Watchdog) -> float:
    measure(graph, args, wd)
    return measure(graph, args, wd)


def time_cell(arms: dict[str, Callable[[], None]], outputs: Callable[[], list[torch.Tensor]], label: str,
              args: argparse.Namespace, wd: Watchdog) -> dict:
    """Time one history or cell (collective): the eager call of arm A, one graph per arm, the optional graph == eager
    check and the alternating rounds. Returns its ``rounds``, ``graph_equals_eager``, per-arm ``<arm>_ms`` and
    ``<arm>_cv`` and, with ``--pair``, ``ratio`` and ``arms_bitwise``."""
    torch.cuda.synchronize()
    dist.barrier()
    with wd.bounded(REPLAY_DEADLINE_S, f"eager {label}"):
        arms["A"]()
    eager = outputs()
    graphs = {}
    for arm, call in arms.items():
        graphs[arm] = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graphs[arm]):
            call()
    point = {"rounds": []}
    if args.eager_check:
        with wd.bounded(REPLAY_DEADLINE_S, "graph check"):
            graphs["A"].replay()
        same = all(torch.equal(x, y) for x, y in zip(eager, outputs()))
        point["graph_equals_eager"] = agree_all(same)
    snaps = {}
    for r in range(args.rounds):
        order = list(graphs) if r % 2 == 0 else list(reversed(graphs))
        rec = {}
        for arm in order:
            rec[arm] = second_of_two(graphs[arm], args, wd)
            snaps[arm] = outputs()
        rec["order"] = order
        if args.pair:
            rec["ratio"] = rec["A"] / rec["B"]
        point["rounds"].append(rec)
    for arm in graphs:
        ms = [rec[arm] for rec in point["rounds"]]
        point[f"{arm}_ms"] = statistics.median(ms)
        point[f"{arm}_cv"] = statistics.pstdev(ms) / statistics.fmean(ms)
    if args.pair:
        point["ratio"] = geomean(rec["ratio"] for rec in point["rounds"])
        point["arms_bitwise"] = agree_all(all(torch.equal(x, y) for x, y in zip(snaps["A"], snaps["B"])))
    return point


def result_suffix(point: dict, args: argparse.Namespace) -> str:
    """The optional parts of a RESULT line: the second arm and the graph == eager check."""
    out = ""
    if args.pair:
        out += f" B {point['B_ms']:.4f} ms ratio {point['ratio']:.5f} arms_bitwise {point['arms_bitwise']}"
    if args.eager_check:
        out += f" graph==eager {point['graph_equals_eager']}"
    return out


def gpu_sharing(device: torch.device) -> list[str]:
    """Why the timing may not have had the eight GPUs to itself (collective; empty: exclusive): a process other than
    the rank's own holds a rank's GPU, or a rank cannot list its GPU's processes (no NVML)."""
    listing = torch.cuda.list_gpu_processes(device)
    if not listing.startswith("GPU:"):
        mine = "GPU process list unavailable"
    else:
        pids = [int(m) for m in re.findall(r"process\s+(\d+)", listing)]
        mine = "other GPU processes" if any(p != os.getpid() for p in pids) else ""
    rows = [None] * WORLD
    dist.all_gather_object(rows, mine)
    return sorted({r for r in rows if r})


def fill_input_rows(x: torch.Tensor, device: torch.device) -> None:
    g = torch.Generator(device=device).manual_seed(INPUT_SEED)
    x.copy_((torch.randn(x.shape, generator=g, device=device) * 0.2).bfloat16())


def run_collectively(what: str, fn: Callable, *args, **kwargs):
    """``fn(*args, **kwargs)`` on every rank; every rank stops when it failed on any (a rank that stops alone leaves
    the others waiting in the eight-rank kernels)."""
    error, result = None, None
    try:
        result = fn(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001 - every rank raises below, after the ranks agree
        error = f"{type(exc).__name__}: {exc}"
    if not agree_all(error is None):
        raise SystemExit(f"{what} failed: {error or 'on another rank'}")
    return result


# ------------------------------------------------------------------------------------- single-request stack
def run_single(args: argparse.Namespace, contexts: list[int], rank: int, device: torch.device, wd: Watchdog) -> dict:
    model = ModelConfig(num_layers=args.layers, dense_ffn_layers=tuple(range(min(args.dense, args.layers))))
    cfg = EngineConfig(model=model, world_size=WORLD, attention_parallel="tp7_index1", max_context=max(contexts) + 2048)
    weights = Tp7MoeWeights(SyntheticWeights(model, rank, device, world_size=WORLD), checkpoint_router=False)
    aux_layers = tuple(l for l in weights.draft_config().target_layers if l < args.layers)
    state = allocate_state(cfg, rank, device, aux_layers=len(aux_layers))
    stack = IaMoeStackAttentionTp7Wrapper()
    t0 = time.time()
    stack.plan(rank=rank, world_size=WORLD, device=device, cache_capacity=cfg.cache_capacity,
               layers=Bias0Layers(StackLayerArgs(weights, model, MOE_ALL_PLAN_TENSORS), model, args.bias_scale),
               first_layer=0, lookahead_distance=model.lookahead_distance, lookahead_source=model.lookahead_source)
    torch.cuda.synchronize()
    plan_s = time.time() - t0
    if rank == 0:
        logger.info("planned %d layers (dense %d, bias x%s) in %.1f s; cache capacity %d", args.layers, args.dense,
                    args.bias_scale, plan_s, cfg.cache_capacity)
    fill_single_prefix(state.caches, rank, device, cfg.local_blocks)
    a = state.act
    fill_input_rows(a.x[0], device)
    ring = [a.ring[i] for i in range(model.ring_slots)]
    caches = [layer.as_dict() for layer in state.caches]
    aux = [a.aux[k] for k in range(len(aux_layers))]
    past = torch.zeros(1, dtype=torch.int32, device=device)
    positions = torch.zeros(8, dtype=torch.int64, device=device)

    def call() -> None:
        stack.run(a.x[0], a.zeros, past=past, past_max=cfg.max_context, positions=positions, rope=state.rope,
                  ring=ring, caches=caches, idx_force_begin=model.idx_force_begin, idx_force_end=model.idx_force_end,
                  hidden_states=a.hidden, residual_out=a.residual, output=a.output, route_ids=a.route_ids,
                  attn_out=a.attn_out, aux=aux, aux_layers=aux_layers)

    def outputs() -> list[torch.Tensor]:
        return [t.clone() for t in (a.hidden, a.residual, a.output, a.attn_out, a.route_ids, *aux)]

    report = {"path": args.path, "layers": args.layers, "dense": args.dense, "bias_scale": args.bias_scale,
              "aux_layers": list(aux_layers), "warmup": args.warmup, "iters": args.iters, "rounds": args.rounds,
              "pair": args.pair, "plan_seconds": round(plan_s, 1), "cache_capacity": cfg.cache_capacity,
              "torch": torch.__version__, "device": torch.cuda.get_device_name(device),
              "gpu_sharing": gpu_sharing(device), "points": []}
    arms = {"A": call, "B": call} if args.pair else {"A": call}
    for P in contexts:
        past.fill_(P)
        positions.copy_(torch.arange(P, P + 8, dtype=torch.int64, device=device))
        point = {"P": P, **time_cell(arms, outputs, f"P={P}", args, wd)}
        point["D_last_layer"] = distinct_experts(a.route_ids)
        point["nonfinite"] = not agree_all(all(bool(torch.isfinite(t).all()) for t in (a.hidden, a.output)))
        point["gpu_sharing"] = gpu_sharing(device)
        report["points"].append(point)
        if rank == 0:
            logger.info("RESULT P=%d A %.4f ms (cv %.4f)%s D=%d", P, point["A_ms"], point["A_cv"],
                        result_suffix(point, args), point["D_last_layer"])
        torch.cuda.synchronize()
        dist.barrier()
    stack.close()
    return report


# ------------------------------------------------------------------------------------- single request, paged pools
def run_paged(args: argparse.Namespace, contexts: list[int], rank: int, device: torch.device, wd: Watchdog) -> dict:
    """The single-request stack on paged pools: a multi-request plan of the same layers (its MoE pages, B = 2 geometry)
    and the paged plan adopting them; per history one request with permuted pages and a legal prefix."""
    model = ModelConfig(num_layers=args.layers, dense_ffn_layers=tuple(range(min(args.dense, args.layers))))
    weights = Tp7MoeWeights(SyntheticWeights(model, rank, device, world_size=WORLD))
    aux_layers = tuple(l for l in weights.draft_config().target_layers if l < args.layers)
    max_context = max(contexts)
    geometry = {"max_requests": PAGED_REQUESTS, "max_context": max_context,
                "pool_pages": pages_of(max_context) + SPARE_PAGES}
    lookahead = {"first_layer": 0, "lookahead_distance": model.lookahead_distance,
                 "lookahead_source": model.lookahead_source}
    batch_stack = IaMoeStackTp7BatchWrapper()
    t0 = time.time()
    batch_stack.plan(rank=rank, world_size=WORLD, device=device, batch_capacity=MIN_REQUESTS,
                     index_key_capacity=index_key_capacity_for([max_context] * MIN_REQUESTS),
                     layers=BatchLayers(StackLayerArgs(weights, model, MOE_ALL_PLAN_TENSORS), model, args.bias_scale),
                     segmented=True, **geometry, **lookahead)
    torch.cuda.synchronize()
    batch_plan_s = time.time() - t0
    torch.cuda.empty_cache()
    free_before = torch.cuda.mem_get_info(device)[0]
    t0 = time.time()
    stack = IaMoeStackTp7PagedWrapper()
    stack.plan(rank=rank, world_size=WORLD, device=device, layers=AttentionLayers(weights, model), moe_from=batch_stack,
               **geometry, **lookahead)
    torch.cuda.synchronize()
    plan_s = time.time() - t0
    torch.cuda.empty_cache()
    plan_bytes = free_before - torch.cuda.mem_get_info(device)[0]  # its attention / index pages and its slab
    rows = [None] * WORLD
    dist.all_gather_object(rows, plan_bytes)
    if rank == 0:
        logger.info("planned %d layers (dense %d, bias x%s): multi-request plan %.1f s, paged plan %.1f s, slab "
                    "%.1f MiB, paged plan bytes per rank %s MiB; %s", args.layers, args.dense, args.bias_scale,
                    batch_plan_s, plan_s, stack.slab_bytes / (1 << 20), [round(b / (1 << 20)) for b in rows],
                    geometry)
    caches = run_collectively("pool allocation", allocate_paged_caches, rank, device, layers=args.layers,
                              pool_pages=geometry["pool_pages"], max_requests=geometry["max_requests"])
    requests = batch_stack.make_requests()
    rope = rope_table(max_context + TOKENS_PER_REQUEST, model.rope_dim, model.rope_theta, model.rope_yarn, device)
    rows8 = (TOKENS_PER_REQUEST, model.hidden)
    bf16 = {"dtype": torch.bfloat16, "device": device}
    x, residual, hidden, residual_out, output, attn_out = (torch.zeros(rows8, **bf16) for _ in range(6))
    route_ids = torch.zeros((TOKENS_PER_REQUEST, TOP_EXPERTS), dtype=torch.int32, device=device)
    ring = [torch.zeros(rows8, **bf16) for _ in range(model.ring_slots)]
    aux = [torch.zeros(rows8, **bf16) for _ in aux_layers]
    fill_input_rows(x, device)
    real_index = rank == 0 and args.ki_mode == "real"
    index_weights = index_prefix_weights(weights, args.layers).__getitem__ if real_index else None

    def call(parity: int) -> None:
        stack.run(x, residual, requests=requests, parity=parity,
                  positions=requests.positions[parity][:TOKENS_PER_REQUEST], rope=rope, ring=ring, caches=caches,
                  idx_force_begin=model.idx_force_begin, idx_force_end=model.idx_force_end, hidden_states=hidden,
                  residual_out=residual_out, output=output, route_ids=route_ids, attn_out=attn_out, aux=aux,
                  aux_layers=aux_layers)

    def outputs() -> list[torch.Tensor]:
        return [t.clone() for t in (hidden, residual_out, output, attn_out, route_ids, *aux)]

    def prepare(batch: PagedBatch) -> None:
        (rid,), (past,) = batch.req_ids, batch.pasts
        requests.write_pages(rid, batch.tables.table[rid][batch.tables.table[rid] >= 0].tolist())
        for parity in (0, 1):
            write_request(requests, parity, rid, past)
            validate_request(requests, parity)
        fill_paged_prefix(caches, rank, batch, rope=rope, index_weights=index_weights, ki_mode=args.ki_mode)
        torch.cuda.synchronize()

    report = {"path": args.path, "layers": args.layers, "dense": args.dense, "bias_scale": args.bias_scale,
              "ki_mode": args.ki_mode, "aux_layers": list(aux_layers), "warmup": args.warmup, "iters": args.iters,
              "rounds": args.rounds, "pair": args.pair, "plan_seconds": round(plan_s, 1),
              "multi_request_plan_seconds": round(batch_plan_s, 1), "geometry": geometry,
              "slab_bytes": stack.slab_bytes, "paged_plan_bytes_per_rank": rows, "torch": torch.__version__,
              "device": torch.cuda.get_device_name(device), "gpu_sharing": gpu_sharing(device), "points": []}
    # Arm A reads parity 0 and arm B parity 1 of the same request: the A/A pair also covers the parity switch.
    arms = {"A": partial(call, 0), "B": partial(call, 1)} if args.pair else {"A": partial(call, 0)}
    for P in contexts:
        batch = make_batch([P], seed=zlib.crc32(f"paged{P}".encode()), max_requests=geometry["max_requests"],
                           max_context=max_context, pool_pages=geometry["pool_pages"])
        run_collectively(f"P={P}: request table and prefix", prepare, batch)
        point = {"P": P, "rid": batch.req_ids[0], **time_cell(arms, outputs, f"P={P}", args, wd)}
        point["D_last_layer"] = distinct_experts(route_ids)
        point["nonfinite"] = not agree_all(all(bool(torch.isfinite(t).all()) for t in (hidden, output)))
        point["gpu_sharing"] = gpu_sharing(device)
        report["points"].append(point)
        if rank == 0:
            logger.info("RESULT paged P=%d A %.4f ms (cv %.4f)%s D=%d", P, point["A_ms"], point["A_cv"],
                        result_suffix(point, args), point["D_last_layer"])
        torch.cuda.synchronize()
        dist.barrier()
    stack.close()
    batch_stack.close()
    return report


# ------------------------------------------------------------------------------------- multi-request stack
def index_prefix_weights(weights: Tp7MoeWeights, layers: int) -> dict[int, dict[str, torch.Tensor]]:
    """Rank0's index-key tensors of every layer a real-mode prefix reads, made once for all cells (the prefix asks
    for them once per layer and request)."""
    out = {}
    for layer in range(layers):
        ia = weights.ia(layer)
        out[layer] = {name: ia[name] for name in INDEX_PREFIX_TENSORS}
    return out


def prepare_cell(requests: BatchRequests, caches: list[dict], rank: int, batch: PagedBatch, private: int,
                 rope: torch.Tensor, index_weights: Callable[[int], dict] | None, ki_mode: str) -> None:
    """Both parities' request tables of ``batch`` (content-checked), then its prefix in every layer's pools."""
    for parity in (0, 1):
        write_batch(requests, parity, batch)
        requests.validate_requests(parity, allow_shared_history=private > 0)
    fill_paged_prefix(caches, rank, batch, rope=rope, index_weights=index_weights, ki_mode=ki_mode)
    torch.cuda.synchronize()


def snapshot(tensors: Sequence[torch.Tensor], rows: int) -> list[torch.Tensor]:
    """Copies of the first ``rows`` rows: the rows of the call (later rows keep an earlier, larger cell's values)."""
    return [t[:rows].clone() for t in tensors]


def run_batch(args: argparse.Namespace, cells: list[Cell], rank: int, device: torch.device, wd: Watchdog) -> dict:
    model = ModelConfig(num_layers=args.layers, dense_ffn_layers=tuple(range(min(args.dense, args.layers))))
    # The multi-request MoE plan takes the FP32 checkpoint router: the synthetic BF16 router becomes the FP32 gate
    # whose BF16 rounding it is, as in the stack's validation.
    weights = Tp7MoeWeights(SyntheticWeights(model, rank, device, world_size=WORLD))
    aux_layers = tuple(l for l in weights.draft_config().target_layers if l < args.layers)
    geometry = plan_geometry(cells, args.alias_history)
    pool_bytes = pool_bytes_per_rank(geometry, args.layers)
    stack = IaMoeStackTp7BatchWrapper()
    t0 = time.time()
    stack.plan(rank=rank, world_size=WORLD, device=device, **geometry,
               layers=BatchLayers(StackLayerArgs(weights, model, MOE_ALL_PLAN_TENSORS), model, args.bias_scale),
               first_layer=0, lookahead_distance=model.lookahead_distance, lookahead_source=model.lookahead_source,
               segmented=args.segmented)
    torch.cuda.synchronize()
    plan_s = time.time() - t0
    if rank == 0:
        logger.info("planned %d layers (dense %d, bias x%s) in %.1f s; %s; pools %.2f GiB (rank0), %.2f GiB (ranks "
                    "1..7)", args.layers, args.dense, args.bias_scale, plan_s, geometry,
                    pool_bytes["rank0"] / (1 << 30), pool_bytes["ranks_1_7"] / (1 << 30))
    caches = run_collectively("pool allocation", allocate_paged_caches, rank, device, layers=args.layers,
                              pool_pages=geometry["pool_pages"], max_requests=geometry["max_requests"])
    requests = stack.make_requests()
    rope = rope_table(geometry["max_context"] + TOKENS_PER_REQUEST, model.rope_dim, model.rope_theta, model.rope_yarn,
                      device)
    rows = (requests.rows_cap, model.hidden)
    bf16 = {"dtype": torch.bfloat16, "device": device}
    x, residual, hidden, residual_out, output, attn_out = (torch.zeros(rows, **bf16) for _ in range(6))
    route_ids = torch.zeros((requests.rows_cap, TOP_EXPERTS), dtype=torch.int32, device=device)
    ring = [torch.zeros(rows, **bf16) for _ in range(model.ring_slots)]
    aux = [torch.zeros(rows, **bf16) for _ in aux_layers]
    fill_input_rows(x, device)
    real_index = rank == 0 and args.ki_mode == "real"
    index_weights = index_prefix_weights(weights, args.layers).__getitem__ if real_index else None
    row_outputs = (hidden, residual_out, output, attn_out, route_ids, *aux)

    def call(parity: int) -> None:
        stack.run(x, residual, requests=requests, parity=parity, positions=requests.positions[parity], rope=rope,
                  ring=ring, caches=caches, idx_force_begin=model.idx_force_begin, idx_force_end=model.idx_force_end,
                  hidden_states=hidden, residual_out=residual_out, output=output, route_ids=route_ids,
                  attn_out=attn_out, aux=aux, aux_layers=aux_layers)

    report = {"path": args.path, "grid": args.grid, "layers": args.layers, "dense": args.dense,
              "bias_scale": args.bias_scale, "ki_mode": args.ki_mode, "alias_history": args.alias_history,
              "segmented": args.segmented, "aux_layers": list(aux_layers), "warmup": args.warmup,
              "iters": args.iters, "rounds": args.rounds, "pair": args.pair, "plan_seconds": round(plan_s, 1),
              "geometry": geometry, "pool_bytes_per_rank": pool_bytes, "torch": torch.__version__,
              "device": torch.cuda.get_device_name(device), "gpu_sharing": gpu_sharing(device), "cells": []}
    # Arm A reads parity 0 and arm B parity 1 of the same batch: the A/A pair also covers the parity switch.
    arms = {"A": partial(call, 0), "B": partial(call, 1)} if args.pair else {"A": partial(call, 0)}
    for cell in cells:
        private = private_pages(cell, args.alias_history)
        n = TOKENS_PER_REQUEST * cell.batch
        batch = make_cell_batch(cell, cell.pasts(), private, geometry)
        t0 = time.time()
        run_collectively(f"cell {cell.label}: request tables and prefix", prepare_cell, requests, caches, rank, batch,
                         private, rope, index_weights, args.ki_mode)
        if rank == 0:
            logger.info("cell %s: request tables and %d-layer prefix in %.1f s", cell.label, args.layers,
                        time.time() - t0)
        point = {**cell_summary(cell, private),
                 **time_cell(arms, partial(snapshot, row_outputs, n), cell.label, args, wd)}
        point["D_last_layer"] = distinct_experts(route_ids[:n])
        point["nonfinite"] = not agree_all(all(bool(torch.isfinite(t[:n]).all()) for t in (hidden, output)))
        point["gpu_sharing"] = gpu_sharing(device)
        report["cells"].append(point)
        if rank == 0:
            logger.info("RESULT %s%s B=%d A %.4f ms (cv %.4f)%s D=%d", cell.label,
                        f" alias {private}" if private else "", cell.batch, point["A_ms"], point["A_cv"],
                        result_suffix(point, args), point["D_last_layer"])
        torch.cuda.synchronize()
        dist.barrier()
    stack.close()
    return report


def main() -> int:
    args, cells = parse()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if args.dry_run:
        for line in dry_run(args, cells):
            print(json.dumps(line))
        return 0
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    assert dist.get_world_size() == WORLD, "the TP7 stack runs on eight ranks"
    wd = Watchdog()
    if args.path == "single":
        report = run_single(args, single_contexts(args, cells), rank, device, wd)
        entries = report["points"]
    elif args.path == "paged":
        report = run_paged(args, single_contexts(args, cells), rank, device, wd)
        entries = report["points"]
    else:
        report = run_batch(args, cells, rank, device, wd)
        entries = report["cells"]
    ok = all(p.get("graph_equals_eager", True) and p.get("arms_bitwise", True) and not p["nonfinite"] for p in entries)
    # A formal measurement needs the eight GPUs to itself: checked before the first and after every history or cell.
    sharing = sorted({*report["gpu_sharing"], *(r for p in entries for r in p["gpu_sharing"])})
    report["other_gpu_processes"] = bool(sharing)
    report["status"] = "FAIL" if not ok else "INVALID" if sharing else "PASS"
    if rank == 0:
        args.out.write_text(json.dumps(report, indent=1) + "\n")
        logger.info("RESULT %s %s -> %s%s", report["status"], args.path, args.out,
                    f" ({', '.join(sharing)}: not a formal measurement)" if sharing else "")
    dist.barrier()
    dist.destroy_process_group()
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
