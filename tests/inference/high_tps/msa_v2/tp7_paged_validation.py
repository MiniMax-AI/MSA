"""Eight-GPU checks of the single-request TP7 stack on the paged pools (one process per GPU of one node).

    torchrun --standalone --nproc-per-node=8 -m tests.inference.high_tps.msa_v2.tp7_paged_validation \\
        --checks precision,equivalence,dense_batch --out result.json

Every plan of the stack (``IaMoeStackTp7PagedWrapper``) adopts the MoE pages of a multi-request plan of the same layers
(segmented, the serving form); both stacks share the pools and the ``BatchRequests`` of the window. Every call runs
under a 30 s deadline; every decision that changes the number of kernel calls is collective.

precision    per single-layer window (``--layers``: the dense-FFN layers 0..3 and sparse layers) and history
             (``--contexts``), one request at that past with permuted pages and a legal prefix (K history
             E4M3(randn x 1.0), the real index keys: the attention gate's service distribution), the layer on its own
             inputs against the staged golden:
             - attention rows within ATTN_MAX_REL (3 %) relative L2 of the staged exact-softmax golden on the kernel's
               selection (``tp7_batch_attn_reference.rank_golden``, the multi-request stack's golden at B = 1); the
               step's E4M3 K rows at their pool rows against the golden's (at most CODE_FLIP_MAX of the codes off);
             - index (rank0): ``tp7_batch_indexer_check.check_index_call`` on the layer's projection rows, Q image and
               selection and the pools before and after the call (the Q image, the ring rows and the completed block's
               index keys bit for bit, exact selected IDs from rounded FP16 keys with lowest-ID tie breaking,
               no other index-key or ring byte changed), and no projection element beyond the BF16 midpoint
               certificate. The FP64 projection margin is a separate diagnostic;
             - MoE: hidden / output rows within MOE_MAX_REL (2e-3) of the staged MoE golden on the kernel's attention
               rows, norm statistic and expert choice; residual_out = BF16(attn_out + residual);
             - router (sparse layers): the kernel's partial logits within the FP32 accumulation bound of the exact
               dot product of the normalized BF16 activations and the BF16 gate;
             - no pool byte changed outside the step's rows, every output equal on the eight ranks, a graph replay
               equal to the eager call.
equivalence  the same request at ``--equivalence-contexts`` on layers ``--equivalence-layers``, its KV bytes (K rows,
             index keys, raw-key ring) at two page placements of one pool, an ascending page run under one resident id
             and a shuffled set of pages under another: every output and every byte the step writes, read back through
             each placement's block table, bitwise equal.
dense_batch  dense-FFN layer ``--dense-layer``: the request's rows from the single stack and from the multi-request
             stack (B = 2, the request in slot 0 and a second request) on the same pools and input rows: the attention
             rows and the layer's output rows of the two stacks within ATTN_MAX_REL relative L2 of each other, the same
             expert choice; the single stack's layer gated as in precision.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist

from inference.high_tps.msa_v2.runtime.config import ModelConfig
from inference.high_tps.msa_v2.runtime.rope import rope_table
from inference.high_tps.msa_v2.runtime.weights import StackLayerArgs
from inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7 import interface as tp7
from inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_batch import interface as tp7_batch
from inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_paged import interface as paged
from tests.inference.high_tps.msa_v2 import tp7_batch_attn_reference as A
from tests.inference.high_tps.msa_v2 import tp7_batch_fixtures as F
from tests.inference.high_tps.msa_v2 import tp7_batch_reference as R
from tests.inference.high_tps.msa_v2.runtime_reference import SyntheticWeights

CHECKS = ("precision", "equivalence", "dense_batch")
WORLD = 8
TOKENS = paged.TOKENS
HIDDEN = tp7.HIDDEN
DEADLINE = 30.0  # one call: a persistent kernel that does not finish in 30 s is deadlocked
PLAN_DEADLINE = 1800.0  # a plan (the first one of a process builds the extensions)
K_SCALE = A.SERVICE_K_SCALE  # the K history of the attention gate's service distribution
CODE_FLIP_MAX = 2e-3  # the largest fraction of the step's K codes that may differ from the golden's
SPARE_PAGES = 3
MAX_REQUESTS = 8  # resident ids of a window's plans
PRECISION_LAYERS = "0,1,2,3,4,35,67"
# 0: the first step; 2041 and 4093: the step completes a block; 4601: its rows straddle two pages; 131064 / 131080: just
# below / above the index kernel's long-history threshold (8192 blocks); 1048568: a 1M history.
PRECISION_CONTEXTS = "0,1000,2041,4093,4601,131064,131080,1048568"
EQUIVALENCE_LAYERS = "1,35"
EQUIVALENCE_CONTEXTS = "2041,4601,131080"
DENSE_LAYER = 1
DENSE_CONTEXT = 4093


class AttentionLayers:
    """The attention-half plan arguments of every layer (``IA_PLAN_TENSORS`` and ``idx_lookahead``): what a plan that
    adopts its MoE pages reads. Lazy, one layer at a time."""

    def __init__(self, weights, model: ModelConfig) -> None:
        self.weights, self.model = weights, model

    def __len__(self) -> int:
        return self.model.num_layers

    def __getitem__(self, layer: int) -> dict:
        if not 0 <= layer < self.model.num_layers:
            raise IndexError(layer)
        return {**self.weights.ia(layer), "idx_lookahead": int(self.model.lookahead_on(layer))}


class _Window:
    """Layers ``first .. first + count - 1`` of a full layer sequence."""

    def __init__(self, layers, first: int, count: int) -> None:
        self.layers, self.first, self.count = layers, first, count

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, i: int) -> dict:
        if not 0 <= i < self.count:
            raise IndexError(i)
        return self.layers[self.first + i]


class Ctx:
    def __init__(self) -> None:
        self.rank = int(os.environ["LOCAL_RANK"])
        self.device = torch.device("cuda", self.rank)
        torch.cuda.set_device(self.device)
        torch.backends.cuda.matmul.allow_tf32 = False
        dist.init_process_group("nccl", device_id=self.device)
        if dist.get_world_size() != WORLD:
            raise SystemExit("the stack runs on eight ranks")
        self.wd = F.Watchdog()


def _gather_equal(t: torch.Tensor) -> bool:
    parts = [torch.empty_like(t) for _ in range(WORLD)]
    dist.all_gather(parts, t.contiguous())
    return all(torch.equal(parts[0], p) for p in parts[1:])


def _gather_weight(value: torch.Tensor, dim: int) -> torch.Tensor:
    parts = [torch.empty_like(value) for _ in range(WORLD)]
    dist.all_gather(parts, value.contiguous())
    return torch.cat(parts, dim=dim)


def _all_reduce_sum(t: torch.Tensor) -> torch.Tensor:
    dist.all_reduce(t)
    return t


def _collect(failures: list[str]) -> list[list[str]]:
    rows: list = [None] * WORLD
    dist.all_gather_object(rows, failures)
    return rows


def _int_list(text: str) -> list[int]:
    return [int(x) for x in text.split(",") if x]


class Window:
    """One layer planned twice on the same pools: the multi-request stack (B = 2 .. ``batch_capacity``, the MoE pages)
    and the single-request stack adopting its MoE pages; the pools, the ``BatchRequests`` and the row tensors."""

    def __init__(self, ctx: Ctx, model: ModelConfig, layer: int, *, max_context: int, pool_pages: int) -> None:
        self.ctx, self.model, self.layer = ctx, model, layer
        dev = ctx.device
        self.weights = F.Tp7MoeWeights(SyntheticWeights(model, ctx.rank, dev, world_size=WORLD))
        full = F.BatchLayers(StackLayerArgs(self.weights, model, tp7_batch.MOE_ALL_PLAN_TENSORS), model, 0.0)
        geometry = {"max_requests": MAX_REQUESTS, "max_context": max_context, "pool_pages": pool_pages}
        self.batch = tp7_batch.IaMoeStackTp7BatchWrapper()
        with ctx.wd.bounded(PLAN_DEADLINE, f"plan the multi-request stack of layer {layer}"):
            self.batch.plan(rank=ctx.rank, world_size=WORLD, device=dev, batch_capacity=tp7_batch.MIN_REQUESTS,
                            index_key_capacity=tp7_batch.index_key_capacity_for([max_context] * 2),
                            layers=_Window(full, layer, 1), first_layer=layer,
                            lookahead_distance=model.lookahead_distance, lookahead_source=model.lookahead_source,
                            segmented=True, **geometry)
        self.stack = paged.IaMoeStackTp7PagedWrapper()
        with ctx.wd.bounded(PLAN_DEADLINE, f"plan the single-request stack of layer {layer}"):
            self.stack.plan(rank=ctx.rank, world_size=WORLD, device=dev,
                            layers=_Window(AttentionLayers(self.weights, model), layer, 1), first_layer=layer,
                            lookahead_distance=model.lookahead_distance, lookahead_source=model.lookahead_source,
                            moe_from=self.batch, **geometry)
        self.ext = self.stack._ext
        self.requests = self.batch.make_requests()
        self.caches = tp7_batch.allocate_paged_caches(ctx.rank, dev, layers=1, pool_pages=pool_pages,
                                                      max_requests=MAX_REQUESTS)
        self.rope = rope_table(max_context + 64, model.rope_dim, model.rope_theta, model.rope_yarn, dev)
        rows = self.requests.rows_cap
        bf = {"dtype": torch.bfloat16, "device": dev}
        self.x, self.residual = torch.zeros(rows, HIDDEN, **bf), torch.zeros(rows, HIDDEN, **bf)
        self.ring = [torch.zeros(rows, HIDDEN, **bf) for _ in range(model.ring_slots)]
        self.out = {k: torch.zeros(rows, HIDDEN, **bf) for k in ("hidden_states", "residual_out", "output", "attn_out")}
        self.out["route_ids"] = torch.zeros(rows, tp7.TOP_EXPERTS, dtype=torch.int32, device=dev)

    @property
    def look(self) -> bool:
        return bool(self.stack._layers[0].look)

    def fill(self, batch: F.PagedBatch, *, seed: int) -> None:
        """The block-table rows of the batch's requests, a legal prefix in their pages and seeded input rows."""
        for rid in batch.req_ids:
            self.requests.write_pages(rid, batch.tables.table[rid][batch.tables.table[rid] >= 0].tolist())
        F.fill_paged_prefix(self.caches, self.ctx.rank, batch, rope=self.rope,
                            index_weights=lambda i: self.weights.ia(self.layer + i), seed=seed, ki_mode="real",
                            k_scale=K_SCALE)
        g = torch.Generator(device=self.ctx.device).manual_seed(seed + 17)
        for t in (self.x, self.residual, *self.ring):
            t.copy_((torch.randn(t.shape, generator=g, device=self.ctx.device) * 0.2).bfloat16())

    def call(self, parity: int = 0) -> None:
        """The single-request stack on the request of parity ``parity``."""
        self.stack.run(self.x[:TOKENS], self.residual[:TOKENS], requests=self.requests, parity=parity,
                       positions=self.requests.positions[parity][:TOKENS], rope=self.rope,
                       ring=[r[:TOKENS] for r in self.ring], caches=self.caches,
                       idx_force_begin=self.model.idx_force_begin, idx_force_end=self.model.idx_force_end,
                       **{k: v[:TOKENS] for k, v in self.out.items()})

    def call_batch(self, parity: int) -> None:
        """The multi-request stack on the requests of parity ``parity``."""
        self.batch.run(self.x, self.residual, requests=self.requests, parity=parity,
                       positions=self.requests.positions[parity], rope=self.rope, ring=self.ring, caches=self.caches,
                       idx_force_begin=self.model.idx_force_begin, idx_force_end=self.model.idx_force_end, **self.out)

    def pools(self) -> dict:
        return {k: (v.clone() if v is not None else None) for k, v in self.caches[0].items()}

    def restore(self, saved: dict) -> None:
        for k, v in saved.items():
            if v is not None:
                self.caches[0][k].copy_(v)

    def snapshot(self, n: int = TOKENS) -> dict[str, torch.Tensor]:
        return {k: v[:n].clone() for k, v in self.out.items()}

    def close(self) -> None:
        self.stack.close()
        self.batch.close()


def _single_batch(w: Window, past: int, *, seed: int, mode: str = "permuted", first_page: int = 0) -> F.PagedBatch:
    return F.make_batch([past], seed=seed, max_requests=MAX_REQUESTS, max_context=w.requests.max_context,
                        pool_pages=w.requests.pool_pages, mode=mode, first_page=first_page)


def _load_single(w: Window, batch: F.PagedBatch, parity: int = 0) -> None:
    (rid,), (past,) = batch.req_ids, batch.pasts
    paged.write_request(w.requests, parity, rid, past)
    paged.validate_request(w.requests, parity)


def _rank_weights(ctx: Ctx, ia: dict) -> dict:
    """This rank's attention golden weights (its TP7 heads of the gathered wq / wo; collective)."""
    out = dict(ia)
    full = {k: _gather_weight(ia[k], d) for k, d in (("wq", 0), ("wq_scales", 0), ("wo", 1), ("wo_scales", 1))}
    if ctx.rank:
        h0, nh = tp7.head_base_of_rank(ctx.rank), tp7.heads_of_rank(ctx.rank)
        for k, width, d in (("wq", 256, 0), ("wq_scales", 256, 0), ("wo", 192, 1), ("wo_scales", 6, 1)):
            out[k] = full[k].narrow(d, h0 * width, nh * width).contiguous()
    return out


def _index_gate(ctx: Ctx, w: Window, batch: F.PagedBatch, x_idx: torch.Tensor, before: dict,
                index_weights: dict) -> tuple[list[str], dict, torch.Tensor]:
    """Rank0's index of the call (collective): the failures and statistics of ``check_index_call`` on the layer's
    index state and the pools (rank0), and the selection of every token, int64 [8, 128] (-1 padded), on every
    rank."""
    from tests.inference.high_tps.msa_v2 import tp7_batch_indexer_check as IC

    flat = torch.full((TOKENS, tp7.TOP_K_BLOCKS), -1, dtype=torch.long, device=ctx.device)
    failures, stats = [], {}
    if ctx.rank == 0:
        state = w.stack._layers[0].index
        flat.copy_(state["ids"].long())
        after = w.caches[0]
        call = IC.IndexCall(pasts=list(batch.pasts), rids=list(batch.req_ids), x_idx=x_idx, weights=index_weights,
                            rope=w.rope, block_table=batch.tables.table, ring_before=before["idx_tail"],
                            ki_codes_before=before["pool_ki"], ki_scales_before=before["pool_ki_scales"],
                            force_begin=w.model.idx_force_begin, force_end=w.model.idx_force_end, epoch=None)
        views = IC.IndexViews(qk=state["qk"].clone(), q_images=state["q_image"].clone().view(1, -1),
                              ids=state["ids"].clone(), records=None, ring_after=after["idx_tail"],
                              ki_codes_after=after["pool_ki"], ki_scales_after=after["pool_ki_scales"], hist_rows=None,
                              group_rows=None)
        r = IC.check_index_call(call, views)
        failures = [f"index: {f}" for f in r.failures]
        if r.other:
            failures.append(f"index: {r.other} projection elements beyond the BF16 midpoint certificate")
        stats = {"tokens": r.tokens, "selections_equal_exact": r.exact_selections, "projection_certified": r.certified,
                 "projection_other": r.other}
    dist.broadcast(flat, src=0)
    return failures, stats, flat


def _gate_layer(ctx: Ctx, w: Window, batch: F.PagedBatch, before: dict) -> R.PrecisionReport:
    """The window's layer on its own inputs: attention, step K rows, index, MoE and router gates (collective)."""
    (rid,), (past,) = batch.req_ids, batch.pasts
    rep = R.PrecisionReport(w.layer)
    x_in, r_in = w.x[:TOKENS], w.residual[:TOKENS]
    res = (x_in.float() + r_in.float()).bfloat16()
    ia = w.weights.ia(w.layer)
    index_weights = {"idx_wq": _gather_weight(ia["idx_wq"], 0), "idx_wq_scales": _gather_weight(ia["idx_wq_scales"], 0),
                     **{k: ia[k] for k in ("idx_wk", "idx_wk_scales", "input_gamma", "idx_q_gamma", "idx_k_gamma",
                                           "idx_compress_query")}}
    x_idx = (w.ring[(w.layer - w.model.lookahead_distance) % len(w.ring)][:TOKENS] if w.look
             else x_in.float() + r_in.float())
    failures, rep.stats["index"], flat = _index_gate(ctx, w, batch, x_idx, before, index_weights)
    rep.failures += failures
    lists = [row[row >= 0].cpu() for row in flat]
    golden_weights = _rank_weights(ctx, ia)
    codes = torch.zeros(2, dtype=torch.int64, device=ctx.device)
    if ctx.rank:
        g = A.rank_golden(golden_weights, tp7.heads_of_rank(ctx.rank), x_in, r_in, batch.slots, before["cache"],
                          batch.tables.table, w.rope, lists, None)
        parts = (g.staged.float(), g.pure.double())
        k_rows = R.gather_k_rows(w.caches[0]["cache"], batch.tables.table, rid, past + TOKENS)[past:]
        got = k_rows.view(torch.float8_e4m3fn).double()
        codes[0], codes[1] = got.numel(), int((got != g.step_k).sum())
        del g
    else:
        zeros = torch.zeros((TOKENS, HIDDEN), dtype=torch.float32, device=ctx.device)
        parts = (zeros, zeros.double())
    dist.all_reduce(codes)
    k_n, k_off = codes.tolist()
    rep.stats["step_k_codes"] = {"codes": k_n, "off_golden": k_off}
    if k_off > CODE_FLIP_MAX * k_n:
        rep.failures.append(f"step K codes off the golden: {k_off} / {k_n} (at most {CODE_FLIP_MAX:g})")
    golden = A.combine_ranks(A.gather_partials(parts[0], ctx.rank), "staged")
    pure = A.combine_ranks(A.gather_partials(parts[1], ctx.rank), "pure")
    gate = A.attention_gate(w.out["attn_out"][:TOKENS], golden, 1, pure=pure, mode=A.gate_mode(k_scale=K_SCALE,
                                                                                                 shape="topk"))
    rep.failures += gate.failures
    rep.stats.update(gate.stats)
    dense = w.layer in w.model.dense_ffn_layers
    moe_w = {k: v for k, v in w.weights.moe(w.layer).items() if not (dense and k in F.SHARED_EXPERT)}
    moe_state = w.stack._layers[0].moe
    rs = w.ext._read_moe_norm(moe_state)[:, 0].contiguous().view(torch.float32).view(TOKENS, 1)
    out = {k: v[:TOKENS] for k, v in w.out.items()}
    g = R.moe_golden_rows(out["attn_out"], res, moe_w, "mxfp8" if dense else "nvfp4", out["route_ids"],
                          reduce=_all_reduce_sum, substitutes={"rs": rs})
    R.moe_gate(rep, out, g, TOKENS)
    if not torch.equal(out["residual_out"], g["residual_out"]):
        rep.failures.append("residual_out differs from BF16(attn_out + residual)")
    if not dense:
        from tests.inference.high_tps.msa_v2 import tp7_batch_moe_reference as M

        part = M.decode_router_partials(w.ext._read_router_partials(moe_state))
        router = M.router_logit_gate(M.router_golden(out["attn_out"], res, moe_w, rs),
                                     SimpleNamespace(router_partials=part))
        rep.failures += [f"router: {f}" for f in router.failures]
        rep.stats.update({f"router_{k}" if not k.startswith("router") else k: v for k, v in router.stats.items()})
    else:
        rep.stats["router_logit_gate"] = "n/a: dense-FFN layer (zero router)"
    return rep


# ============================================================================================ precision
def check_precision(ctx: Ctx, args) -> dict:
    model = ModelConfig()
    contexts = _int_list(args.contexts)
    max_context = max(contexts)
    pool_pages = F.pages_of(max_context) + SPARE_PAGES
    report = {"cells": []}
    for layer in _int_list(args.layers):
        w = Window(ctx, model, layer, max_context=max_context, pool_pages=pool_pages)
        for past in contexts:
            seed = 7000 + 131 * layer + past % 100003
            batch = _single_batch(w, past, seed=seed)
            w.fill(batch, seed=seed)
            _load_single(w, batch)
            before = w.pools()
            rows_before = {k: v.clone() for k, v in w.out.items()}
            with ctx.wd.bounded(DEADLINE, f"layer {layer} P={past} eager"):
                w.call()
            eager = w.snapshot()
            failures = R.page_guard(before, w.caches[0], R.step_writes(batch.tables.table, batch.slots))
            failures += R.rows_guard(rows_before, w.out, TOKENS)
            rep = _gate_layer(ctx, w, batch, before)
            failures += rep.failures
            rec = {"layer": layer, "P": past, "rid": batch.req_ids[0], "look": w.look, "precision": rep.stats,
                   "ranks_equal": F.agree_all(all(_gather_equal(v) for v in eager.values()))}
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                w.call()
            with ctx.wd.bounded(DEADLINE, f"layer {layer} P={past} replay"):
                graph.replay()
            rec["graph_equals_eager"] = F.agree_all(all(torch.equal(eager[k], w.out[k][:TOKENS]) for k in eager))
            del graph
            rec["failures"] = _collect(failures)
            rec["ok"] = not any(rec["failures"]) and rec["ranks_equal"] and rec["graph_equals_eager"]
            report["cells"].append(rec)
            if ctx.rank == 0:
                print(f"RESULT precision layer {layer} P={past} ok={rec['ok']} attn_rel_l2="
                      f"{rep.stats.get('attn_rel_l2_max', float('nan')):.4f}", flush=True)
            del before
        w.close()
    report["cells_run"] = [[c["layer"], c["P"]] for c in report["cells"]]
    report["status"] = "PASS" if report["cells"] and all(c["ok"] for c in report["cells"]) else "FAIL"
    return report


# ============================================================================================ equivalence
def _request_bytes(w: Window, table: torch.Tensor, rid: int, past: int) -> list[torch.Tensor]:
    """The request's KV bytes on this rank, read through its block-table row: the K rows of positions 0 .. past + 7
    (ranks 1..7) or the index keys of its blocks and its raw-key ring (rank0)."""
    c = w.caches[0]
    if w.ctx.rank:
        return [R.gather_k_rows(c["cache"], table, rid, past + TOKENS).clone()]
    codes, scales = R.gather_index_keys(c["pool_ki"], c["pool_ki_scales"], table, rid, -(-(past + TOKENS) // 16))
    return [codes.clone(), scales.clone(), c["idx_tail"][rid].clone()]


def check_equivalence(ctx: Ctx, args) -> dict:
    model = ModelConfig()
    contexts = _int_list(args.equivalence_contexts)
    max_context = max(contexts)
    need = F.pages_of(max_context)
    pool_pages = 2 * need + SPARE_PAGES
    report = {"cells": []}
    for layer in _int_list(args.equivalence_layers):
        w = Window(ctx, model, layer, max_context=max_context, pool_pages=pool_pages)
        for past in contexts:
            seed = 9100 + 17 * layer + past % 100003
            n = F.pages_of(past)
            # placement A: resident id 1 on the ascending run 0 .. n - 1; placement B: resident id 5 on a shuffled
            # set of the pages above the run
            rid_a, rid_b = 1, 5
            table = F.BlockTables(MAX_REQUESTS, w.requests.max_context, pool_pages)
            table.table[rid_a, :n] = torch.arange(n, dtype=torch.int32)
            perm = torch.randperm(pool_pages - need, generator=torch.Generator().manual_seed(seed))[:n] + need
            table.table[rid_b, :n] = perm.to(torch.int32)
            batch_a = F.PagedBatch([past], [rid_a], table, MAX_REQUESTS, w.requests.max_context)
            batch_b = F.PagedBatch([past], [rid_b], table, MAX_REQUESTS, w.requests.max_context)
            w.fill(batch_a, seed=seed)
            w.requests.write_pages(rid_b, perm.tolist())
            c = w.caches[0]
            pages_a, pages_b = torch.arange(n, device=ctx.device), perm.to(ctx.device)
            if ctx.rank:
                k = c["cache"].view(-1, F.PAGE_TOKENS, F.HEAD_DIM)
                k[pages_b] = k[pages_a]
            else:
                for key in ("pool_ki", "pool_ki_scales"):
                    v = c[key].view(-1, F.PAGE_BLOCKS, *c[key].shape[1:])
                    v[pages_b] = v[pages_a]
                c["idx_tail"][rid_b].copy_(c["idx_tail"][rid_a])
            saved = w.pools()
            runs = {}
            for name, batch, parity in (("ascending", batch_a, 0), ("shuffled", batch_b, 1)):
                w.restore(saved)
                _load_single(w, batch, parity)
                with ctx.wd.bounded(DEADLINE, f"equivalence layer {layer} P={past} {name}"):
                    w.call(parity)
                runs[name] = (w.snapshot(), _request_bytes(w, table.table, batch.req_ids[0], past))
            (out_a, kv_a), (out_b, kv_b) = runs["ascending"], runs["shuffled"]
            same_out = all(torch.equal(out_a[k], out_b[k]) for k in out_a)
            same_kv = all(torch.equal(a, b) for a, b in zip(kv_a, kv_b))
            rec = {"layer": layer, "P": past, "pages": n, "outputs_bitwise": F.agree_all(same_out),
                   "written_bytes_bitwise": F.agree_all(same_kv)}
            rec["ok"] = rec["outputs_bitwise"] and rec["written_bytes_bitwise"]
            report["cells"].append(rec)
            if ctx.rank == 0:
                print(f"RESULT equivalence layer {layer} P={past} ok={rec['ok']}", flush=True)
            del saved, runs
        w.close()
    report["cells_run"] = [[c["layer"], c["P"]] for c in report["cells"]]
    report["status"] = "PASS" if report["cells"] and all(c["ok"] for c in report["cells"]) else "FAIL"
    return report


# ============================================================================================ dense layer vs batch
def check_dense_batch(ctx: Ctx, args) -> dict:
    model = ModelConfig()
    layer, past = args.dense_layer, args.dense_context
    if layer not in model.dense_ffn_layers:
        raise SystemExit(f"--dense-layer {layer} is not a dense-FFN layer")
    other = past - 517  # the second request of the multi-request call
    pool_pages = F.pages_of(past) + F.pages_of(other) + SPARE_PAGES
    w = Window(ctx, model, layer, max_context=past, pool_pages=pool_pages)
    seed = 9900 + layer
    batch = F.make_batch([past, other], seed=seed, max_requests=MAX_REQUESTS, max_context=past, pool_pages=pool_pages)
    w.fill(batch, seed=seed)
    single = F.PagedBatch([past], batch.req_ids[:1], batch.tables, MAX_REQUESTS, past)
    _load_single(w, single, 0)
    F.write_batch(w.requests, 1, batch)
    w.requests.validate_requests(1)
    saved = w.pools()
    with ctx.wd.bounded(DEADLINE, "dense layer: single-request stack"):
        w.call(0)
    out_single = w.snapshot()
    rep_single = _gate_layer(ctx, w, single, saved)
    w.restore(saved)
    with ctx.wd.bounded(DEADLINE, "dense layer: multi-request stack"):
        w.call_batch(1)
    out_batch = w.snapshot()
    failures = []
    stats = {}
    for key in ("attn_out", "output"):
        rel = float(R.rel_l2_requests(out_single[key], out_batch[key], 1)[0])
        stats[f"{key}_rel_l2_single_vs_batch"] = rel
        if not rel <= R.ATTN_MAX_REL:
            failures.append(f"{key}: the single and the multi-request stack differ by rel L2 {rel:.4f} > "
                            f"{R.ATTN_MAX_REL}")
    if not torch.equal(out_single["route_ids"], out_batch["route_ids"]):
        failures.append("the two stacks chose different experts")
    stats["single_attn_rel_l2_vs_golden"] = rep_single.stats.get("attn_rel_l2_max")
    stats["single_gate_failures"] = rep_single.failures[:8]
    rec = {"layer": layer, "P": past, "second_request_past": other, **stats,
           "ranks_equal": F.agree_all(all(_gather_equal(v) for v in (*out_single.values(), *out_batch.values())))}
    rec["failures"] = _collect(failures + rep_single.failures)
    rec["ok"] = not any(rec["failures"]) and rec["ranks_equal"]
    if ctx.rank == 0:
        print(f"RESULT dense_batch layer {layer} P={past} ok={rec['ok']} attn single/batch "
              f"{stats['attn_out_rel_l2_single_vs_batch']:.4f}", flush=True)
    w.close()
    return {"cells": [rec], "cells_run": [[layer, past]], "status": "PASS" if rec["ok"] else "FAIL"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checks", default=",".join(CHECKS))
    ap.add_argument("--layers", default=PRECISION_LAYERS, help="precision: single-layer windows")
    ap.add_argument("--contexts", default=PRECISION_CONTEXTS, help="precision: request histories")
    ap.add_argument("--equivalence-layers", default=EQUIVALENCE_LAYERS)
    ap.add_argument("--equivalence-contexts", default=EQUIVALENCE_CONTEXTS)
    ap.add_argument("--dense-layer", type=int, default=DENSE_LAYER)
    ap.add_argument("--dense-context", type=int, default=DENSE_CONTEXT)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    checks = args.checks.split(",")
    unknown = sorted(set(checks) - set(CHECKS))
    if unknown:
        raise SystemExit(f"unknown checks {unknown}; known: {CHECKS}")
    ctx = Ctx()
    report = {"checks": checks, "torch": torch.__version__, "device": torch.cuda.get_device_name(ctx.device)}
    run = {"precision": check_precision, "equivalence": check_equivalence, "dense_batch": check_dense_batch}
    for name in checks:
        report[name] = run[name](ctx, args)
        torch.cuda.synchronize()
        dist.barrier()
    report["status"] = "PASS" if all(report[c]["status"] == "PASS" for c in checks) else "FAIL"
    if ctx.rank == 0:
        args.out.write_text(json.dumps(report, indent=1) + "\n")
        print(f"RESULT {report['status']} {','.join(checks)} -> {args.out}", flush=True)
    dist.barrier()
    dist.destroy_process_group()
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
