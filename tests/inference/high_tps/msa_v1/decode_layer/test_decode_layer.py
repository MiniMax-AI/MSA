"""Layer-wise precision of the decode layer against an FP32 golden (eight GPUs: Attention DP2 x TP4, MoE TP8).

Every layout (n_0, n_1) of LAYOUTS (each Attention request-count range on both groups, every mega MoE kernel and a
group without requests) runs through the public API (create_decode_layer_context, create_attention_runner with
backend=None (non-mega), "mega" and the long variant of "mega" (variant="long") on the one shared context,
create_moe_dp2tp8_runner, create_decode_layer_runner(structure="module-pipeline"), one MoE runner serving the
pipelines of every kind). Per layout and Attention kind, each half of the layer is
compared, on the same quantized weights and KV pool bytes, with the FP32 golden and with a torch emulation of the
documented rounding points (golden.py), both fed the golden's inputs of that half:

* Attention half (input = the layer input): the MXFP8 attention output, the new K / V / KI cache rows, the
  attention residual and the post-attention norm;
* MoE half (input = the golden post-attention rows and residual, rounded to BF16): the MoE output;
* the whole layer (Attention then MoE on the kernel's own rows): the layer output, against the golden layer and
  the emulated layer.

A half passes when its error against the golden, relative L2 over all ranks, is at most RATIO_BAR times the
emulation's (the design error) and the kernel's distance from the emulation is at most GAP_BAR times the design
error; the layer output has the RATIO_BAR bound. Exact checks: the fixtures' indexer key path identical on the four
ranks of a group (the TP-replicated layout the mega Attention's context-parallel indexer mode relies on), the
selected pages (all visible pages when at most 16 are visible, else ascending with the local page last), cache bytes
outside the call's new rows untouched, bitwise identical rows on the four ranks of a group, bitwise run-to-run
determinism, one CUDA Graph per kind over all layouts equal to eager, a two-layer chain (layer_input = the previous
plan's output) equal to two separate calls, the layer with the non-mega MoE (inference.high_tps.msa_v1.moe) equal to
the layer with the mega MoE on every layout the non-mega MoE serves, the layer with the long variant of the mega
Attention equal to the layer with its default modules bit for bit (the (32, 32) layout holds a request of 2048
history pages in each group, which the long modules score context-parallel: fixtures.LONG_LAYOUTS), and rejected
invalid calls on every rank.

    ALLOW_JIT=1 torchrun --standalone --nproc-per-node=8 \\
        -m tests.inference.high_tps.msa_v1.decode_layer.test_decode_layer [--quick] [--kinds non-mega mega mega-long]
"""

import argparse
import hashlib
import json
import logging
import os
import time
from datetime import timedelta

import torch
import torch.distributed as dist

from inference.high_tps.msa_v1.attention import AttentionCache, AttentionConfig, create_attention_runner
from inference.high_tps.msa_v1.decode_layer import create_decode_layer_context, create_decode_layer_runner
from inference.high_tps.msa_v1 import moe as non_mega_moe
from inference.high_tps.msa_v1.mega_moe import create_moe_dp2tp8_runner, select_kernel

from tests.inference.high_tps.msa_v1.decode_layer import fixtures as fx
from tests.inference.high_tps.msa_v1.decode_layer import golden
from tests.inference.high_tps.msa_v1.mega_attention import fixtures as attention_fx

logger = logging.getLogger(__name__)
LAYOUTS = ((1, 0), (0, 1), (1, 1), (2, 1), (2, 2), (3, 3), (5, 4), (8, 8), (9, 8), (12, 13), (16, 16), (17, 16),
           (24, 25), (32, 32))  # fmt: skip
QUICK = ((1, 0), (0, 1), (1, 1), (2, 2), (5, 4), (13, 12), (17, 16), (32, 32))
CHAIN = ((5, 4), (17, 16))
# The Attention kinds and their create_attention_runner arguments.
KINDS = {"non-mega": dict(backend=None), "mega": dict(backend="mega"),
         "mega-long": dict(backend="mega", variant="long")}
RATIO_BAR = 1.10  # kernel error / design error against the golden
GAP_BAR = 0.5  # kernel-to-emulation distance / design error
GATED = ("attention_output", "k_rows", "v_rows", "ki_rows", "attention_residual", "post_attention_norm",
         "moe_output")  # fmt: skip
GLOBAL_SCALES = {"k": "k_dequant_scale", "v": "v_dequant_scale", "ki": "ki_dequant_scale"}


def digest(tensor):
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


class Layout:
    """One layout's operands on this rank (its group's requests) and its plan per Attention kind."""

    def __init__(self, device, rank, index, requests, args, moe_weights):
        self.index, self.requests = index, requests
        self.group = rank // fx.GROUP_RANKS
        self.local = requests[self.group]
        kv_lens = fx.call_kv_lens(index, requests)
        start = 0 if self.group == 0 else requests[0]
        self.operands = None
        if self.local:
            self.operands = fx.GroupOperands(device, args.seed + 7 * index, rank, kv_lens[start:start + self.local])
        self.moe_weights = fx.with_own_router(moe_weights)
        self.routes = fx.synthetic_routes(sum(requests), torch.Generator().manual_seed(args.seed + 31 * index))
        self.plans = {}

    def label(self):
        return f"{self.requests[0]}+{self.requests[1]}"

    def prepare(self, context, attention_runners):
        moe = create_moe_dp2tp8_runner(weights=self.moe_weights, tp_context=context.moe)
        for kind, attention in attention_runners.items():
            layer = create_decode_layer_runner(structure="module-pipeline", attention=attention, moe=moe)
            operands = self.operands.operands(context.attention_buffers(self.local)) if self.local else {}
            self.plans[kind] = layer.prepare(requests=self.requests, q_len=8, **operands)
        self.fc2_alpha = moe.fc2_alpha

    def restore(self):
        if self.local:
            self.operands.restore()


def run_synchronized(function, group):
    torch.cuda.synchronize()
    dist.barrier(group=group)
    started = time.time()
    result = function()  # A run exceeding 30 seconds is a deadlock.
    torch.cuda.synchronize()
    return result, (time.time() - started) * 1e3


def attention_snapshot(layout, plan):
    """Clones of the kernel's Attention results of this group's requests (None for a group without requests)."""
    if not layout.local:
        return None
    buffers, rows = plan.attention.buffers, 8 * layout.local
    snapshot = dict(
        selection=buffers.kv_block_indexes[:rows, 0].clone(),
        output_bytes=buffers.output[:rows].view(torch.uint8).clone(),
        output=golden.kernel_attention_output(buffers, rows),
        residual=buffers.attention_residual[:rows].clone(),
        norm=buffers.post_attention_norm[:rows].clone(),
        untouched=layout.operands.untouched_outside_new_rows(),
    )
    for name in fx.CACHE_FIELDS:
        snapshot["cache_" + name] = layout.operands.new_rows(name).clone()
    return snapshot


def selection_failures(layout, selection):
    """The selected pages of every row: all visible pages (ascending, -1 padded) when at most 16 are visible, else
    16 ascending unique pages with the local page last."""
    failures = []
    rows = selection.cpu().tolist()
    for b, kv in enumerate(layout.operands.kv_lens):
        for r in range(8):
            got = rows[8 * b + r]
            visible = (kv - 8 + r) // fx.PAGE + 1
            if visible <= 16:
                ok = got == list(range(visible)) + [-1] * (16 - visible)
            else:
                ok = got == sorted(got) and len(set(got)) == 16 and got[0] >= 0 and got[-1] == visible - 1
            if not ok:
                failures.append(f"request {b} row {r}: selected pages {got}")
    return failures[:4]


def attention_reference(layout, attention_weights, selection, config, attention_group, *, emulate):
    """This group's Attention half (golden, or the emulation) on this rank, with the kernel's page selection."""
    ops = layout.operands
    raw = golden.projection(attention_weights, ops.layer_input, config, emulate=emulate)
    q, k, v, qi, ki = golden.heads(attention_weights, raw, ops.positions, ops.cos_sin, config)
    new = {"k": k, "v": v, "ki": ki}
    tokens_new = {"k": k, "v": v}
    if emulate:
        q = golden.e4m3(q)
        for name in ("k", "v", "ki"):
            data, scale = golden.nvfp4_rows(new[name], getattr(config, GLOBAL_SCALES[name]))
            new[name] = golden.decode_nvfp4(data, scale, getattr(config, GLOBAL_SCALES[name]))
            if name != "ki":
                tokens_new[name] = golden.dequantize_cache(data, scale.view(torch.float8_e4m3fn))
    outputs = []
    for b, kv in enumerate(ops.kv_lens):
        rows = slice(8 * b, 8 * b + 8)
        table = ops.cache.kv_indices[b]
        keys, values = (
            golden.request_tokens(ops.pristine[name], ops.pristine[name + "_scale"], table, kv,
                                  tokens_new[name][rows], qmul4=emulate,
                                  global_scale=getattr(config, GLOBAL_SCALES[name]))
            for name in ("k", "v")
        )
        outputs.append(golden.attention_core(q[rows], keys, values, selection[rows], kv, config, emulate=emulate))
    attention = torch.cat(outputs)
    if emulate:
        attention = golden.mxfp8_output(attention)
    partial = golden.output_projection(attention_weights, attention, emulate=emulate).cpu()
    parts = [torch.empty_like(partial) for _ in range(fx.GROUP_RANKS)]
    dist.all_gather(parts, partial, group=attention_group)
    device = ops.layer_input.device
    residual, norm = golden.attention_tail([part.to(device) for part in parts], ops.layer_input, attention_weights,
                                           config, emulate=emulate)
    return dict(output=attention, k_rows=new["k"], v_rows=new["v"], ki_rows=new["ki"], residual=residual, norm=norm)


def gather_rows(rows, group, device):
    """The call's rows [8 R, 6144] FP32 of both groups (group 0 first), on every rank."""
    return fx.gather_call_rows(rows if rows is not None else torch.empty((0, fx.HIDDEN), device=device), group)


def moe_reference(layout, weights, hidden, residual, group, rank, *, emulate):
    """This group's MoE output rows (golden, or the emulation) for the call rows `hidden` / `residual` [8 R, 6144]
    and the route ids of every call token."""
    partial, ids = golden.moe_partial(weights, hidden, layout.fc2_alpha, emulate=emulate)
    parts = [torch.empty_like(partial.cpu()) for _ in range(dist.get_world_size(group))]
    dist.all_gather(parts, partial.cpu(), group=group)
    output = golden.moe_output([part.to(hidden.device) for part in parts], residual, emulate=emulate)
    start = 0 if layout.group == 0 else 8 * layout.requests[0]
    return output[start:start + 8 * layout.local], ids


class Report:
    """Per-check verdicts agreed by every rank (each rank contributes its own failures)."""

    def __init__(self, group, rank):
        self.group, self.rank, self.results = group, rank, []

    def record(self, name, failures, **details):
        everyone = [None] * dist.get_world_size(self.group)
        dist.all_gather_object(everyone, list(failures)[:4], group=self.group)
        bad = [f"rank {r}: {item}" for r, items in enumerate(everyone) for item in items]
        self.results.append(dict(case=name, passed=not bad, failures=bad[:12], **details))
        if self.rank == 0:
            logger.info("%s %s %s", name, "PASS" if not bad else "FAIL " + "; ".join(bad[:3]),
                        json.dumps(details) if details else "")


def group_consistency(tensors, group, rank):
    """Names of the tensors that differ between the four ranks of this rank's data-parallel group."""
    mine = {name: digest(value) for name, value in tensors.items()}
    everyone = [None] * dist.get_world_size(group)
    dist.all_gather_object(everyone, mine, group=group)
    first = fx.GROUP_RANKS * (rank // fx.GROUP_RANKS)
    return sorted({name for r in range(first, first + fx.GROUP_RANKS) for name in mine
                   if everyone[r].get(name) != mine[name]})


def check_layout(layout, kinds, attention_weights, config, context, report, rank):
    """The precision matrix of one layout for every Attention kind (collective over the eight ranks)."""
    group, device = context.moe.group, context.device
    started = time.time()
    # The indexer key path of the operands is identical on the four ranks of the group (the layout the mega kernels'
    # context-parallel indexer mode relies on: with other keys on the other ranks, the long modules' selection of a
    # long request would differ from the head-sharded one).
    layout.restore()
    key_path = {}
    if layout.local:
        key_path["indexer_key_path"] = attention_fx.indexer_key_path_digest(
            attention_weights, layout.operands.cache, layout.operands.layer_input)
    report.record(f"layout {layout.label()} indexer key path replicated",
                  [f"{name} differs between the ranks of the group"
                   for name in group_consistency(key_path, group, rank)])
    first, times = {}, {}
    for kind in kinds:  # Attention half alone: its results and page selection
        layout.restore()
        plan = layout.plans[kind]
        if plan.attention is not None:
            _, times[kind] = run_synchronized(plan.attention.run, context.attention_group)
        first[kind] = attention_snapshot(layout, plan)
    references = {}
    for kind in kinds:
        if layout.local:
            selection = first[kind]["selection"]
            references[kind] = {
                mode: attention_reference(layout, attention_weights, selection, config, context.attention_group,
                                          emulate=mode == "emulation")
                for mode in ("golden", "emulation")
            }
    lead = kinds[0]
    layer_outputs = {}
    norm_g = references[lead]["golden"]["norm"] if layout.local else None
    residual_g = references[lead]["golden"]["residual"] if layout.local else None
    call_norm_g = gather_rows(norm_g, group, device)
    call_residual_g = gather_rows(residual_g, group, device)
    fx.solve_router(layout.moe_weights, call_norm_g, layout.routes, group)
    moe_g, ids_g = moe_reference(layout, layout.moe_weights, call_norm_g, call_residual_g, group, rank,
                                 emulate=False)
    norm_16, residual_16 = call_norm_g.bfloat16().float(), call_residual_g.bfloat16().float()
    moe_e, ids_e = moe_reference(layout, layout.moe_weights, norm_16, residual_16, group, rank, emulate=True)
    rows = slice(8 * layout.requests[0] * layout.group, 8 * layout.requests[0] * layout.group + 8 * layout.local)
    for kind in kinds:
        plan, errors, failures = layout.plans[kind], golden.Errors(), []
        layout.restore()
        output, _ = run_synchronized(plan.run, group)
        layer_k = layer_outputs[kind] = output.clone()
        again = attention_snapshot(layout, plan)
        if layout.local:
            ref = references[kind]
            snap = first[kind]
            for name in ("selection", "output_bytes", "residual", "norm", *("cache_" + f for f in fx.CACHE_FIELDS)):
                if not torch.equal(snap[name], again[name]):
                    failures.append(f"{name} differs between two runs")
            failures += selection_failures(layout, snap["selection"])
            if not snap["untouched"]:
                failures.append("cache bytes outside the new rows changed")
            errors.add("attention_output", snap["output"], ref["emulation"]["output"], ref["golden"]["output"])
            for name in ("k", "v", "ki"):
                scale = getattr(config, GLOBAL_SCALES[name])
                kernel_rows = golden.decode_nvfp4(snap["cache_" + name], snap["cache_" + name + "_scale"], scale)
                errors.add(name + "_rows", kernel_rows, ref["emulation"][name + "_rows"], ref["golden"][name + "_rows"])
            errors.add("attention_residual", snap["residual"], ref["emulation"]["residual"], ref["golden"]["residual"])
            errors.add("post_attention_norm", snap["norm"], ref["emulation"]["norm"], ref["golden"]["norm"])
        # MoE half on the golden inputs: the plan's MoE reads the shared Attention buffers it binds.
        if layout.local:
            plan.moe.hidden.copy_(norm_16[rows])
            plan.moe.residual.copy_(residual_16[rows])
        moe_k, _ = run_synchronized(plan.moe.run, group)
        moe_k = moe_k.clone()
        # The emulated layer: the emulated Attention rows of this kind feeding the emulated MoE.
        emulated = references[kind]["emulation"] if layout.local else None
        call_norm_e = gather_rows(emulated["norm"] if emulated else None, group, device)
        call_residual_e = gather_rows(emulated["residual"] if emulated else None, group, device)
        layer_e, _ = moe_reference(layout, layout.moe_weights, call_norm_e, call_residual_e, group, rank,
                                   emulate=True)
        # The golden layer of this kind: the golden Attention on this kind's pages feeding the golden MoE.
        layer_g = moe_g
        if kind != lead:
            gold = references[kind]["golden"] if layout.local else None
            layer_g, _ = moe_reference(layout, layout.moe_weights,
                                       gather_rows(gold["norm"] if gold else None, group, device),
                                       gather_rows(gold["residual"] if gold else None, group, device),
                                       group, rank, emulate=False)
        same_pages = [None] * dist.get_world_size(group)
        dist.all_gather_object(same_pages, not layout.local or torch.equal(first[kind]["selection"],
                                                                            first[lead]["selection"]), group=group)
        if layout.local:
            errors.add("moe_output", moe_k, moe_e, moe_g)
            errors.add("layer_output", layer_k, layer_e, layer_g)
        failures += [f"{name} differs between the ranks of the group" for name in group_consistency(
            {"layer_output": layer_k, "moe_output": moe_k,
             **({"residual": first[kind]["residual"], "norm": first[kind]["norm"]} if layout.local else {})},
            group, rank)]
        if not torch.equal(ids_g.sort(-1).values, ids_e.sort(-1).values):
            failures.append("the golden and emulated routes differ")
        sums = [None] * dist.get_world_size(group)
        dist.all_gather_object(sums, errors.sums, group=group)
        summary = golden.summarize(sums)
        for name, values in summary.items():
            if not values["finite"]:
                failures.append(f"{name}: non-finite kernel values")
            if values["ratio"] > RATIO_BAR:
                failures.append(f"{name}: kernel error {values['kernel']:.4g} > {RATIO_BAR} x design {values['design']:.4g}")
            if name in GATED and values["gap_ratio"] > GAP_BAR:
                failures.append(f"{name}: kernel-emulation gap {values['gap']:.4g} > {GAP_BAR} x design "
                                f"{values['design']:.4g}")
        compact = {name: {key: round(value, 5) for key, value in values.items() if key != "finite"}
                   for name, values in summary.items()}
        report.record(f"layout {layout.label()} {kind} (MoE {select_kernel(*layout.requests)})", failures,
                      precision=compact, attention_ms=round(times.get(kind, 0.0), 3),
                      same_pages_as_first_kind=all(same_pages))
    if "mega" in kinds and "mega-long" in kinds:
        # The long variant of the mega Attention: the same layer, bit for bit (the Attention results and the layer).
        failures = ["layer_output"] if not torch.equal(layer_outputs["mega"], layer_outputs["mega-long"]) else []
        if layout.local:
            failures += [name for name in ("selection", "output_bytes", "residual", "norm",
                                           *("cache_" + f for f in fx.CACHE_FIELDS))
                         if not torch.equal(first["mega"][name], first["mega-long"][name])]
        report.record(f"layout {layout.label()} mega-long equals mega", [f"{name} differs" for name in failures])
    if rank == 0:
        logger.info("layout %s checked in %.1f s", layout.label(), time.time() - started)


def check_graph(layouts, kind, context, report, rank, replays):
    """One CUDA Graph running every layout's plan of `kind`; each layer's outputs equal eager, bit for bit."""
    group = context.moe.group

    def outputs(layout, plan):
        out = {"layer_output": plan.output}
        if layout.local:
            buffers, rows = plan.attention.buffers, 8 * layout.local
            out.update(residual=buffers.attention_residual[:rows], norm=buffers.post_attention_norm[:rows],
                       output=buffers.output[:rows].view(torch.uint8))
        return out

    eager = []
    for layout in layouts:
        layout.restore()
    for layout in layouts:
        plan = layout.plans[kind]
        plan.run()
        eager.append({name: value.clone() for name, value in outputs(layout, plan).items()})
    torch.cuda.synchronize()
    sinks = [{name: torch.empty_like(value) for name, value in item.items()} for item in eager]
    stream = torch.cuda.Stream(device=context.device)
    stream.wait_stream(torch.cuda.current_stream())
    dist.barrier(group=group)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for layout, sink in zip(layouts, sinks):
            plan = layout.plans[kind]
            plan.run()
            for name, value in outputs(layout, plan).items():
                sink[name].copy_(value)
    torch.cuda.synchronize()
    for replay in range(replays):
        for layout in layouts:
            layout.restore()
        for sink in sinks:
            for value in sink.values():
                value.view(torch.uint8).fill_(0xA5)
        torch.cuda.synchronize()
        dist.barrier(group=group)
        graph.replay()
        torch.cuda.synchronize()
        failures = [f"layout {layout.label()} {name}" for layout, want, got in zip(layouts, eager, sinks)
                    for name in want if not torch.equal(want[name], got[name])]
        report.record(f"graph {kind} replay {replay}", failures)
    del graph


def check_chain(layout, kind, context, layer2_attention, moe2_weights, report):
    """Two layers chained in place (layer 2 reads layer 1's plan.output) equal layer 2 on a copy of layer 1's
    output, bit for bit."""
    group = context.moe.group
    plan1 = layout.plans[kind]
    ops = layout.operands
    cache2 = AttentionCache(**{name: getattr(ops.cache, name).clone() for name in fx.CACHE_FIELDS},
                            kv_indices=ops.cache.kv_indices, indexer_page_table=ops.cache.indexer_page_table)
    pristine2 = {name: getattr(cache2, name).clone() for name in fx.CACHE_FIELDS}
    copy_input = torch.empty_like(plan1.output)
    moe2 = create_moe_dp2tp8_runner(weights=moe2_weights, tp_context=context.moe)
    layer2 = create_decode_layer_runner(structure="module-pipeline", attention=layer2_attention[kind], moe=moe2)
    operands = dict(positions=ops.positions, slot_mapping=ops.slot_mapping, cos_sin_cache=ops.cos_sin,
                    cache=cache2, buffers=context.attention_buffers(layout.local), plan_info=ops.plan_info)
    chained = layer2.prepare(requests=layout.requests, q_len=8, layer_input=plan1.output, **operands)
    separate = layer2.prepare(requests=layout.requests, q_len=8, layer_input=copy_input, **operands)

    def restore():
        layout.restore()
        for name, value in pristine2.items():
            getattr(cache2, name).copy_(value)

    restore()
    run_synchronized(plan1.run, group)
    run_synchronized(chained.run, group)
    want = chained.output.clone()
    restore()
    run_synchronized(plan1.run, group)
    copy_input.copy_(plan1.output)
    run_synchronized(separate.run, group)
    failures = [] if torch.equal(want, separate.output) else ["the in-place chain differs from separate calls"]
    report.record(f"chain {layout.label()} {kind}", failures)


def check_non_mega_moe(layouts, kind, context, attention_runners, report, group_id):
    """The layer with the non-mega MoE (on its own MoE context) returns the output of the layer with the mega MoE,
    bit for bit, for every layout the non-mega MoE serves."""
    group = context.moe.group
    moe_context = non_mega_moe.create_moe_dp2tp8_context(group=group, group_id=group_id)
    try:
        for layout in layouts:
            try:
                kernel = non_mega_moe.select_kernel(*layout.requests)
            except ValueError:
                continue
            moe = non_mega_moe.create_moe_dp2tp8_runner(weights=layout.moe_weights, tp_context=moe_context)
            layer = create_decode_layer_runner(structure="module-pipeline", attention=attention_runners[kind], moe=moe)
            operands = layout.operands.operands(context.attention_buffers(layout.local)) if layout.local else {}
            plan = layer.prepare(requests=layout.requests, q_len=8, **operands)
            layout.restore()
            run_synchronized(layout.plans[kind].run, group)
            want = layout.plans[kind].output.clone()
            layout.restore()
            run_synchronized(plan.run, group)
            failures = [] if torch.equal(want, plan.output) else ["differs from the layer with the mega MoE"]
            report.record(f"layout {layout.label()} {kind} with the non-mega MoE ({kernel})", failures)
    finally:
        torch.cuda.synchronize()
        moe_context.close()


def expect_rejected(report, name, function):
    try:
        function()
    except ValueError:
        report.record(f"rejects {name}", [])
        return
    report.record(f"rejects {name}", ["accepted"])


def check_rejections(layouts, context, attention_runners, report):
    """Invalid calls raise ValueError on every rank (no rank is left waiting in a collective)."""
    by_requests = {layout.requests: layout for layout in layouts}
    moe = create_moe_dp2tp8_runner(weights=layouts[0].moe_weights, tp_context=context.moe)
    attention = next(iter(attention_runners.values()))
    layer = create_decode_layer_runner(structure="module-pipeline", attention=attention, moe=moe)
    two = by_requests[(2, 2)]

    def operands(layout, **changes):
        if not layout.local:
            return dict(changes)
        values = layout.operands.operands(context.attention_buffers(layout.local))
        values.update(changes)
        return values

    expect_rejected(report, "a group without requests in a call of four",
                    lambda: layer.prepare(requests=(4, 0), q_len=8, **operands(two)))
    expect_rejected(report, "q_len 7", lambda: layer.prepare(requests=(2, 2), q_len=7, **operands(two)))
    expect_rejected(report, "a missing cache", lambda: layer.prepare(requests=(2, 2), q_len=8,
                                                                    **operands(two, cache=None)))
    expect_rejected(report, "a request count that differs from the layout",
                    lambda: layer.prepare(requests=(1, 2), q_len=8, **operands(two)))
    single = by_requests[(1, 0)]
    other = by_requests[(0, 1)]
    # Ranks of group 1 hold the operands of the (0, 1) layout; they must not bind them in a (1, 0) call.
    expect_rejected(report, "operands on a group without requests",
                    lambda: layer.prepare(requests=(1, 0), q_len=8,
                                          **(operands(single) if single.local else operands(other))))


def run_suite(group, rank, args):
    device = torch.device("cuda", torch.cuda.current_device())
    config = AttentionConfig()
    report = Report(group, rank)
    kinds = list(args.kinds)
    # One context for every kind: a mega context (peer mappings, as in production) also serves the
    # non-mega runner through the shared workspace layout, and the long mega variant requires the
    # mappings.
    context = create_decode_layer_context(group=group, group_id=f"layer-golden-{args.seed}-{os.environ['MASTER_PORT']}",
                                          attention_backend="mega" if any(kind != "non-mega" for kind in kinds) else None)
    try:
        attention_weights = fx.attention_weights(device, args.seed, rank % fx.GROUP_RANKS)
        moe_weights = fx.moe_weights(device, args.seed, rank)
        attention_runners = {kind: create_attention_runner(weights=attention_weights, tp_context=context.attention,
                                                           **KINDS[kind]) for kind in kinds}
        layouts = [Layout(device, rank, index, requests, args, moe_weights)
                   for index, requests in enumerate(QUICK if args.quick else LAYOUTS)]
        for layout in layouts:
            layout.prepare(context, attention_runners)
        for layout in layouts:
            check_layout(layout, kinds, attention_weights, config, context, report, rank)
        for kind in kinds:
            check_graph(layouts, kind, context, report, rank, args.replays)
        check_non_mega_moe(layouts, kinds[0], context, attention_runners, report,
                           f"layer-golden-non-mega-moe-{args.seed}-{os.environ['MASTER_PORT']}")
        layer2_weights = fx.attention_weights(device, args.seed + 1, rank % fx.GROUP_RANKS)
        layer2_attention = {kind: create_attention_runner(weights=layer2_weights, tp_context=context.attention,
                                                          **KINDS[kind]) for kind in kinds}
        moe2_weights = fx.with_own_router(moe_weights)
        moe2_weights.router_weight.normal_(0.0, 0.01, generator=torch.Generator(device=device).manual_seed(5))
        chain = {layout.requests: layout for layout in layouts}
        for requests in CHAIN:
            if requests in chain:
                for kind in kinds:
                    check_chain(chain[requests], kind, context, layer2_attention, moe2_weights, report)
        if all(requests in chain for requests in ((2, 2), (1, 0), (0, 1))):
            check_rejections(layouts, context, attention_runners, report)
    finally:
        torch.cuda.synchronize()
        context.close()
    return report.results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kinds", nargs="+", choices=tuple(KINDS), default=tuple(KINDS))
    parser.add_argument("--quick", action="store_true", help="eight layouts instead of fourteen")
    parser.add_argument("--replays", type=int, default=2)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--output", default="")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO if os.environ.get("RANK") == "0" else logging.WARNING,
                        format="%(asctime)s %(message)s")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dist.init_process_group("gloo", timeout=timedelta(minutes=60))
    try:
        rank = dist.get_rank()
        if dist.get_world_size() != 8:
            raise ValueError("run eight single-node processes")
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", rank)))
        group = dist.new_group(ranks=list(range(8)), backend="gloo")
        results = run_suite(group, rank, args)
        passed = all(item["passed"] for item in results)
        if rank == 0:
            logger.info(json.dumps({"passed": passed, "checks": len(results),
                                    "failed": [item["case"] for item in results if not item["passed"]]}))
            if args.output:
                with open(args.output, "w") as handle:
                    json.dump({"passed": passed, "checks": results}, handle, indent=1)
        dist.barrier()
        if not passed:
            raise SystemExit(1)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
