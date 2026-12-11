"""Correctness of the mega Attention backend on four GPUs (one TP4 group).

Every call goes through the public API (create_attention_runner(backend="mega") -> prepare -> run)
on dense random MXFP8 weights with random UE8M0 scales, random NVFP4 caches behind random page
tables and real RoPE; the indexer key path (KI projection rows and scales, input_norm, ki_norm, the
KI cache and the page tables) and layer_input are identical on the four ranks, as in the
TP-replicated production layout the context-parallel mode relies on. Per rank and call, against
independent references:

* Q / QI E4M3 codes within one E4M3 step of the FP64 projection (plus two subnormal steps for
  BF16 / E4M3 input-rounding flips of the activation);
* the new K / V / KI cache rows (NVFP4 scale within one E4M3 step, values within one E2M1 step)
  and every other byte of the cache storage untouched, page padding included;
* TopK: ascending, -1 padded, the local page last, and an exact top-15 of the history pages under
  the FP64 page scores of the kernel's own QI / KI bytes, up to the FP32 accumulation bound;
* attention (from the kernel's own Q and TopK) of the valid rows within 2^-2 of the largest
  |reference| of its 32-value MXFP8 group (two E4M3 steps of the group's top binade) of the FP32
  reference;
* residual / post-attention norm within the propagated BF16 rounding bound of the rank-ordered
  TP4 sum.

Against mega_v0 on the same inputs (an independent kernel with the same numerics contract):
the Q / QI codes and the new cache rows differ in at most 1 % of the codes of each output over the
matrix (independent FP32 accumulation orders flip codes near a rounding boundary); the Q / QI
values of the two kernels lie within twice the reference contract of each other where mega_v0's
own code meets it (its codes outside it are reported, not charged to the mega kernel), and the
differing E4M3 scale codes are at most two codes apart; the attention relative L2 error stays within 1.5x of
mega_v0's per case and 1.1x in aggregate (the kernels round probabilities and partial outputs
at different split boundaries: 16 one-page splits against 8 two-page splits).

The context has peer mappings, so a request of at least 4608 history pages is scored
context-parallel over the four ranks: such calls are also compared bitwise with the same calls on
a context without peer mappings, and the kernel's use of its peer-exchange region is checked
through the region's call counters.

Also: bitwise run-to-run determinism (same and fresh runner); one CUDA Graph of three runners
replayed with runtime KV-length changes and in-place changed weights, inputs and caches; mega /
mega_v0 alternation on one TP4 context (every call against the references, every mega call
bitwise equal to the first); strided page tensors; non-default softmax and dequantization scales;
the wait-deadline (wait_timeout_s) build.

Usage:

    ALLOW_JIT=1 torchrun --standalone --nproc-per-node=4 \
        -m tests.inference.high_tps.msa_v1.mega_attention.test_mega_attention
"""

import argparse
import dataclasses
import math
import os

import torch
import torch.distributed as dist

from inference.high_tps.msa_v1.attention import (
    AttentionConfig,
    create_attention_runner,
    create_attention_tp_context,
)

from tests.inference.high_tps.msa_v1.attention.test_backends import (
    reconstruct_mxfp8,
    reference_attention,
)
from tests.inference.high_tps.msa_v1.mega_attention import fixtures as fx
from tests.inference.high_tps.msa_v1.mega_attention import oracle

MATRIX = (
    [(8, kv) for kv in (8, 129, 2048, 2049, 2057, 8192, 32769, 131073, 1048576)]
    + [(3, kv) for kv in (9, 2050, 8192, 131073)]
    + [(1, kv) for kv in (8, 2049, 32769, 1048576)]
)
DETERMINISM = ((8, 32769), (5, 131073))
# The context-parallel indexer mode (a request of at least 4608 history pages on a context with
# peer mappings) beside the longest request below its threshold and a request the mode took below
# 4608 pages before.
CONTEXT_PARALLEL = ((8, 1048576), (1, 1048576), (5, 655361), (8, 589825))
CONTEXT_PARALLEL_SHORT = ((8, 589824), (5, 524289))
GRAPH_STEPS = (8192, 129, 131073, 2049)
ATTENTION_REL_L2_CASE = 1.5  # mega / mega_v0 attention relative L2 error, per case
ATTENTION_REL_L2_TOTAL = 1.10  # mega / mega_v0, aggregated over the matrix
# |attention - reference| / largest |reference| of the 32-value MXFP8 group (measured: mega <= 1/8,
# mega_v0 against the same 16-split reference <= 0.15)
ATTENTION_GROUP_BOUND = 0.25
CODE_MISMATCH_RATE = 0.01  # mega / mega_v0 differing Q / QI / cache-row codes (worst: 0.5%)
CODE_DISTANCE = 2  # largest distance between differing mega / mega_v0 E4M3 scale codes
Q_SLACK = 2.0**-8  # two E4M3 subnormal steps: BF16 / E4M3 input-rounding flips of the activation
WORLD = 4


def gather_all(local):
    parts = [torch.empty_like(local).cpu() for _ in range(WORLD)]
    dist.all_gather(parts, local.cpu())
    return [part.to(local.device) for part in parts]


class Case:
    """One rank-local operand set: weights, cache (and a pristine copy), inputs and plan_info."""

    def __init__(self, device, seed, q_len, kv_len, page_pad=0, rope_rows=None):
        self.device, self.q_len, self.kv_len = device, q_len, kv_len
        self.generator = torch.Generator(device=device).manual_seed(seed)
        self.weights = fx.make_weights(device, self.generator)
        self.cache = fx.make_cache(device, self.generator, kv_len, page_pad)
        self.layer_input = self.random_input()
        fx.replicate_indexer_key_path(self.weights, self.cache, self.layer_input, [kv_len],
                                      fx.shared_seed(q_len, [kv_len], page_pad))
        self.positions = torch.arange(kv_len - 8, kv_len, dtype=torch.int64, device=device)
        self.slot_mapping = fx.slot_mapping_for(self.cache, kv_len, q_len, device)
        self.cos_sin = fx.rope_cache(device, rope_rows or kv_len)
        self.plan_info = fx.make_plan_info(kv_len, device)
        self.pristine = fx.snapshot_cache(self.cache)

    def random_input(self):
        values = torch.randn((8, 6144), generator=self.generator, device=self.device) * 0.75
        return values.to(torch.bfloat16)

    def prepare(self, context, buffers, backend="mega", config=None):
        runner = create_attention_runner(
            weights=self.weights, tp_context=context, backend=backend,
            config=config or AttentionConfig(),
        )
        plan = runner.prepare(
            q_len=self.q_len, layer_input=self.layer_input, positions=self.positions,
            slot_mapping=self.slot_mapping, cos_sin_cache=self.cos_sin, cache=self.cache,
            buffers=buffers, plan_info=self.plan_info,
        )
        return runner, plan

    def set_kv(self, kv_len):
        self.kv_len = kv_len
        self.plan_info.kv_segment_lens.fill_(kv_len)
        self.positions.copy_(torch.arange(kv_len - 8, kv_len, device=self.device))
        self.slot_mapping.copy_(fx.slot_mapping_for(self.cache, kv_len, self.q_len, self.device))


def outputs(buffers, cache):
    names = ("q", "qi", "kv_block_indexes", "output", "output_scale", "attention_residual",
             "post_attention_norm")
    result = {name: getattr(buffers, name).view(torch.uint8).clone() for name in names}
    for name in fx.CACHE_FIELDS:
        result["cache_" + name] = getattr(cache, name).view(torch.uint8).clone()
    return result


def poison(buffers):
    """Fill every output buffer with a fixed pattern, so a call must rewrite all of its outputs."""
    for name in ("q", "qi", "output", "output_scale", "attention_residual", "post_attention_norm"):
        getattr(buffers, name).view(torch.uint8).fill_(0x55)
    buffers.kv_block_indexes.fill_(-7)


def e4m3_order(codes):
    """E4M3 bit patterns mapped to integers in value order (adjacent values differ by one)."""
    codes = codes.to(torch.int32)
    magnitude = codes & 0x7F
    return torch.where(codes & 0x80 != 0, -magnitude, magnitude)


def written_codes(case, buffers):
    """The call's Q / QI codes and the cache rows it wrote, as bytes."""
    rows = case.slot_mapping[case.slot_mapping >= 0]
    codes = {name: getattr(buffers, name).view(torch.uint8).flatten() for name in ("q", "qi")}
    for name in fx.CACHE_FIELDS:
        width = 8 if name.endswith("scale") else 64
        cache = getattr(case.cache, name).contiguous().view(torch.uint8).reshape(-1, width)
        codes[name] = cache[rows].flatten()
    return {name: value.clone() for name, value in codes.items()}


def attention_error(buffers, cache, kv_len, config):
    """FP32 sparse reference of the call's attention (its own Q and TopK) and the squared errors."""
    reference = reference_attention(
        buffers.q, cache, buffers.kv_block_indexes, kv_len, splits=16,
        logit_scale=config.sm_scale * config.k_dequant_scale, v_scale=config.v_dequant_scale,
    )
    value = reconstruct_mxfp8(buffers.output, buffers.output_scale)
    delta = (value.float() - reference).abs()
    squares = (delta.double().pow(2).sum().item(), reference.double().pow(2).sum().item())
    return reference, value, delta, squares


def check_outputs(case, buffers, config, failures, tag=""):
    """Every output of one call against its reference; returns the attention squared errors."""

    def check(name, function):
        try:
            function()
        except AssertionError as error:
            failures.append(f"{tag}{name}: {error}")

    cache = case.cache
    dense = {name: getattr(cache, name).contiguous() for name in fx.CACHE_FIELDS}
    inputs = dict(layer_input=case.layer_input, positions=case.positions,
                  cos_sin_cache=case.cos_sin)
    heads = oracle.reference_projection(inputs, case.weights, config.input_norm_eps,
                                        config.head_norm_eps)

    def e4m3_close(name, got, reference):
        actual = got.view(torch.float8_e4m3fn).double()
        error = (actual - reference.clamp(-448, 448)).abs()
        bad = ~(error <= oracle.e4m3_spacing(reference) * 1.0001 + Q_SLACK)  # NaN fails
        assert not torch.any(bad), (
            f"{int(bad.sum())} codes off by more than one E4M3 step "
            f"(max error {error.max().item():.4g})"
        )

    check("q", lambda: e4m3_close("q", buffers.q.view(torch.uint8), heads[:, :16]))
    check("qi", lambda: e4m3_close("qi", buffers.qi.view(torch.uint8), heads[:, 18]))
    active = case.slot_mapping >= 0
    rows = case.slot_mapping[active]
    global_scales = {"k": config.k_dequant_scale, "v": config.v_dequant_scale,
                     "ki": config.ki_dequant_scale}
    for name, head, scale_name in (("k", 16, "k_scale"), ("v", 17, "v_scale"),
                                   ("ki", 19, "ki_scale")):
        data = dense[name].reshape(-1, 64)
        scale = dense[scale_name].view(torch.uint8).reshape(-1, 8)
        check(name, lambda name=name, data=data, scale=scale, head=head: oracle.assert_nvfp4_close(
            name, data[rows], scale[rows], heads[active, head], global_scales[name]))
        for field in (name, scale_name):
            # The pristine storage plus this call's rows must equal the storage after the call.
            storage = fx.backing(getattr(cache, field))
            view = getattr(cache, field).view(torch.uint8)
            expected = case.pristine[field].clone()
            offset = view.data_ptr() - storage.data_ptr()
            rows_view = expected.as_strided(view.shape, view.stride(), offset)
            pages, slots = rows // 128, rows % 128
            if view.dim() == 4:
                rows_view[pages, 0, slots] = view[pages, 0, slots]
            else:
                rows_view[pages, slots] = view[pages, slots]

            def untouched(field=field, expected=expected, after=storage):
                assert torch.equal(expected, after), (
                    f"{field}: bytes outside the slot_mapping rows changed")

            check(field + "_untouched", untouched)

    kv_len = case.kv_len
    ids = buffers.kv_block_indexes.view(8, 16).cpu()

    def topk_exact():
        scores = oracle.reference_page_scores(
            buffers.qi.view(torch.uint8), dense["ki"], dense["ki_scale"].view(torch.uint8),
            cache.indexer_page_table, kv_len,
        ).cpu()
        qi = buffers.qi.view(torch.float8_e4m3fn).double().abs().cpu()
        ki_max = 6.0 * float(dense["ki_scale"].float().abs().max())  # E2M1 magnitudes <= 6
        for row in range(8):
            visible = (kv_len - 8 + row) // 128 + 1
            got = ids[row].tolist()
            if visible <= 16:
                want = list(range(visible)) + [-1] * (16 - visible)
                assert got == want, f"row {row}: kv_block_indexes {got} != {want}"
                continue
            ordered = got == sorted(got) and len(set(got)) == 16
            assert ordered and got[-1] == visible - 1 and got[0] >= 0, (
                f"row {row}: kv_block_indexes {got} not ascending and unique with the local page "
                f"{visible - 1} last"
            )
            history = scores[row, : visible - 1]
            chosen = torch.tensor(got[:15])
            unselected = torch.ones(visible - 1, dtype=torch.bool)
            unselected[chosen] = False
            # FP32 accumulation of 128 exact E4M3 x E4M3 products:
            # |error| <= 128 * 2^-24 * sum |q k|.
            tolerance = 8e-6 * float(qi[row].sum()) * ki_max + 1e-12
            if unselected.any():
                best_out = float(history[unselected].max())
                worst_in = float(history[chosen].min())
                assert worst_in >= best_out - tolerance, (
                    f"row {row}: a selected page scores {worst_in:.6g} below an unselected page "
                    f"{best_out:.6g} (tolerance {tolerance:.3g})"
                )

    check("topk", topk_exact)

    reference, value, delta, squares = attention_error(buffers, cache, kv_len, config)
    group_max = reference.abs().view(8, 16, 4, 32).amax(-1, keepdim=True).expand(-1, -1, -1, 32)
    relative = (delta / group_max.reshape(8, 16, 128).clamp_min(1e-30))[8 - case.q_len:]

    def attention_close():
        assert torch.isfinite(value).all(), "attention output has non-finite values"
        assert not torch.any(relative > ATTENTION_GROUP_BOUND), (
            f"attention error {relative.max().item():.4g} of its MXFP8 group maximum")

    check("attention", attention_close)

    residual_ref, norm_ref, residual_bound, norm_bound = oracle.reference_tail(
        value, case.weights, case.layer_input, config.post_attention_norm_eps, gather_all)
    q_len = case.q_len
    for name, got, want, limit in (
        ("residual", buffers.attention_residual, residual_ref, residual_bound),
        ("norm", buffers.post_attention_norm, norm_ref, norm_bound),
    ):
        got, want, limit = got[-q_len:].float(), want[-q_len:].float(), limit[-q_len:]
        ratio = ((got - want).abs() / limit).max().item()

        def tail_close(name=name, got=got, ratio=ratio):
            assert torch.isfinite(got).all(), f"{name} has non-finite values"
            assert ratio <= 1.0, f"error {ratio:.2f}x the propagated rounding bound"

        check(name, tail_close)
    return squares


def run_once(plan):
    dist.barrier()
    plan.run()
    torch.cuda.synchronize()


class Results:
    """Per-case verdicts agreed by every rank (each rank checks its own outputs)."""

    def __init__(self, rank):
        self.rank, self.failed = rank, []

    def record(self, name, failures):
        verdicts = [None] * WORLD
        dist.all_gather_object(verdicts, failures)
        bad = [f"rank {rank}: {failure}"
               for rank, items in enumerate(verdicts) for failure in items]
        if self.rank == 0:
            details = "".join(f"\n    {line}" for line in bad[:6])
            print(f"{'FAIL' if bad else 'ok  '} {name}{details}",
                  flush=True)
        if bad:
            self.failed.append(name)


def run_matrix(results, device, rank, context, config, matrix):
    """mega vs the FP64 / FP32 references, and its codes and attention error vs mega_v0's."""
    totals = {"mega": [0.0, 0.0], "mega_v0": [0.0, 0.0]}
    differing, counted, report_excluded = {}, {}, {}
    for index, (q_len, kv_len) in enumerate(matrix):
        case = Case(device, 7919 * index + 1009 * q_len + rank * 100003, q_len, kv_len)
        failures, squares, codes = [], {}, {}
        for backend in ("mega_v0", "mega"):
            fx.restore_cache(case.cache, case.pristine)
            buffers = fx.make_buffers(device)
            runner, plan = case.prepare(context, buffers, backend)
            run_once(plan)
            if backend == "mega":
                squares[backend] = check_outputs(case, buffers, config, failures)
            else:
                squares[backend] = attention_error(buffers, case.cache, kv_len, config)[3]
            codes[backend] = written_codes(case, buffers)
            del plan, runner
        heads = oracle.reference_projection(
            dict(layer_input=case.layer_input, positions=case.positions, cos_sin_cache=case.cos_sin),
            case.weights, config.input_norm_eps, config.head_norm_eps)
        references = {"q": heads[:, :16].reshape(-1), "qi": heads[:, 18].reshape(-1)}
        for name, mega_codes in codes["mega"].items():
            mismatch = mega_codes != codes["mega_v0"][name]
            differing[name] = differing.get(name, 0) + int(mismatch.sum())
            counted[name] = counted.get(name, 0) + mismatch.numel()
            if name in ("k", "v", "ki") or not mismatch.any():
                continue  # packed E2M1 pairs: bounded by the NVFP4 reference check
            if name in references:
                # Q / QI: the two kernels agree within twice the reference contract (one E4M3 step
                # plus Q_SLACK each) where the deprecated kernel itself meets it; mega's own codes
                # are bounded by check_outputs at every element.
                reference = references[name].double().clamp(-448, 448)
                bound = oracle.e4m3_spacing(reference) * 1.0001 + Q_SLACK
                mega_values = mega_codes.view(torch.float8_e4m3fn).double()
                v0_values = codes["mega_v0"][name].view(torch.float8_e4m3fn).double()
                v0_within = (v0_values - reference).abs() <= bound
                excluded = int((mismatch & ~v0_within).sum())
                if excluded:
                    report_excluded[name] = report_excluded.get(name, 0) + excluded
                apart = ((mega_values - v0_values).abs() > 2 * bound) & v0_within
                if apart.any():
                    failures.append(f"{name}: {int(apart.sum())} codes further from mega_v0's than "
                                    f"twice the reference contract")
                continue
            # E4M3 scales: differing codes at most CODE_DISTANCE apart.
            distance = (e4m3_order(mega_codes) - e4m3_order(codes["mega_v0"][name])).abs().max().item()
            if distance > CODE_DISTANCE:
                failures.append(f"{name}: a code {distance} codes from mega_v0's")
        relative = {name: math.sqrt(err / max(ref, 1e-30)) for name, (err, ref) in squares.items()}
        if relative["mega"] > ATTENTION_REL_L2_CASE * relative["mega_v0"] + 1e-6:
            failures.append(f"attention relative L2 {relative['mega']:.4g} > "
                            f"{ATTENTION_REL_L2_CASE} "
                            f"x mega_v0 {relative['mega_v0']:.4g}")
        for name in totals:
            totals[name][0] += squares[name][0]
            totals[name][1] += squares[name][1]
        results.record(f"matrix q={q_len} kv={kv_len}", failures)
    mega_total = math.sqrt(totals["mega"][0] / totals["mega"][1])
    mega_v0_total = math.sqrt(totals["mega_v0"][0] / totals["mega_v0"][1])
    failures = [] if mega_total <= ATTENTION_REL_L2_TOTAL * mega_v0_total else [
        f"aggregate attention relative L2 {mega_total:.5g} > {ATTENTION_REL_L2_TOTAL} x "
        f"mega_v0 "
        f"{mega_v0_total:.5g}"]
    results.record("attention precision aggregate", failures)
    failures = [f"{name}: {differing[name]} of {counted[name]} codes differ from mega_v0's"
                for name in differing if differing[name] > CODE_MISMATCH_RATE * counted[name]]
    results.record("mega / mega_v0 codes aggregate", failures)
    if rank == 0 and report_excluded:
        print("note: mega_v0 codes outside the reference contract, excluded from the agreement "
              f"bound: {report_excluded}", flush=True)


def run_context_parallel(results, device, rank, context, plain_context, config):
    """Calls on the context with peer mappings against the references and bitwise equal to the
    same calls on a context without them; the peer-exchange call counters of the kernel (one u64
    per CTA at the region's offset in the TP4 workspace) advance once per call that uses the
    region and not at all for a request below the threshold."""
    from inference.high_tps.msa_v1.mega_attention import _build as mega_build

    region_offset = 69206016  # csrc/common/kernel/include/tp4_multi_request_layout.hpp
    workspace = context.workspace
    grid = mega_build.get_module(device.index, 1).grid()
    for index, (q_len, kv_len) in enumerate(CONTEXT_PARALLEL + CONTEXT_PARALLEL_SHORT):
        long = index < len(CONTEXT_PARALLEL)
        case = Case(device, 6673 * index + 91 + rank * 100003, q_len, kv_len)
        failures = []
        digests = gather_all(fx.indexer_key_path_digest(case.weights, case.cache, case.layer_input))
        if any(not torch.equal(d, digests[0]) for d in digests):
            failures.append("the replicated indexer key path differs between the ranks")
        buffers = fx.make_buffers(device)
        counters = workspace.peer_bytes(workspace.rank)[region_offset:region_offset + 8 * grid]
        counters = counters.view(torch.int64)
        before = counters.clone()
        runner, plan = case.prepare(context, buffers)
        poison(buffers)
        run_once(plan)
        check_outputs(case, buffers, config, failures, "peer mappings: ")
        got = outputs(buffers, case.cache)
        advanced = counters - before
        if long and (advanced.min() != 1 or advanced.max() != 1):
            failures.append(f"peer-exchange call counters advanced by {advanced.min().item()}.."
                            f"{advanced.max().item()}, expected 1 on every CTA")
        if not long and advanced.max() != 0:
            failures.append("a request below the threshold advanced the peer-exchange call counters")
        del plan, runner
        fx.restore_cache(case.cache, case.pristine)
        poison(buffers)
        runner, plan = case.prepare(plain_context, buffers)
        run_once(plan)
        plain = outputs(buffers, case.cache)
        differing = [name for name in got if not torch.equal(got[name], plain[name])]
        if differing:
            failures.append(f"the context without peer mappings differs in {differing}")
        results.record(f"context-parallel q={q_len} kv={kv_len}", failures)
        del plan, runner, case, got, plain


def run_determinism(results, device, rank, context, cases):
    """Bitwise identical outputs over repeated calls on one runner and on a fresh runner (new
    arena)."""
    for index, (q_len, kv_len) in enumerate(cases):
        case = Case(device, 4243 * index + 77 + rank * 100003, q_len, kv_len)
        buffers = fx.make_buffers(device)
        runner, plan = case.prepare(context, buffers)
        first, failures = None, []
        for call in range(5):
            if call == 4:
                del plan, runner
                runner, plan = case.prepare(context, buffers)
            fx.restore_cache(case.cache, case.pristine)
            buffers.kv_block_indexes.fill_(-7)
            buffers.output.view(torch.uint8).fill_(0x55)
            run_once(plan)
            got = outputs(buffers, case.cache)
            if first is None:
                first = got
                continue
            differing = [name for name in got if not torch.equal(got[name], first[name])]
            if differing:
                kind = "fresh runner" if call == 4 else "same runner"
                failures.append(f"call {call} ({kind}) differs from call 0 in {differing}")
        results.record(f"determinism q={q_len} kv={kv_len}", failures)
        del plan, runner, case


def run_graph(results, device, rank, context, config):
    """One CUDA Graph of three runners (own weights, caches, buffers) on one context, replayed with
    runtime KV-length changes and in-place changed weights, inputs and caches between replays."""
    capacity = max(GRAPH_STEPS)
    layers = []
    for layer in range(3):
        case = Case(device, 991 * layer + 31 + rank * 100003, 8 if layer != 1 else 6, capacity,
                    rope_rows=capacity)
        case.set_kv(GRAPH_STEPS[0])
        buffers = fx.make_buffers(device)
        runner, plan = case.prepare(context, buffers)
        layers.append((case, buffers, runner, plan))
    for _, _, _, plan in layers:
        run_once(plan)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for _, _, _, plan in layers:
            plan.run()
    torch.cuda.synchronize()
    for step, kv_len in enumerate(GRAPH_STEPS):
        failures = []
        for case, _, _, _ in layers:
            if step:
                fx.refill_weights(case.weights, case.generator)
                case.layer_input.copy_(case.random_input())
                fresh = fx.make_cache(device, case.generator, capacity)
                for name in fx.CACHE_FIELDS + ("kv_indices", "indexer_page_table"):
                    getattr(case.cache, name).copy_(getattr(fresh, name))
                del fresh
                fx.replicate_indexer_key_path(case.weights, case.cache, case.layer_input, [capacity],
                                              fx.shared_seed(case.q_len, [capacity], salt=step))
            case.set_kv(kv_len)
            case.pristine = fx.snapshot_cache(case.cache)
        torch.cuda.synchronize()
        dist.barrier()
        graph.replay()
        torch.cuda.synchronize()
        for layer, (case, buffers, _, _) in enumerate(layers):
            check_outputs(case, buffers, config, failures, tag=f"layer {layer} ")
        results.record(f"graph step {step} kv={kv_len}", failures)
    del graph, layers


def run_alternation(results, device, rank, context, config):
    """mega and mega_v0 calls interleaved on one TP4 context (shared mailbox generations):
    every call against the references, and every mega call bitwise equal to the first one.
    (mega_v0's TP4 tail is not bitwise reproducible from call to call: up to one BF16 ulp.)"""
    case = Case(device, 6007 + rank * 100003, 8, 32769)
    failures, first = [], None
    order = ("mega_v0", "mega", "mega_v0", "mega", "mega", "mega_v0", "mega")
    for step, backend in enumerate(order):
        fx.restore_cache(case.cache, case.pristine)
        buffers = fx.make_buffers(device)
        poison(buffers)
        runner, plan = case.prepare(context, buffers, backend)
        run_once(plan)
        check_outputs(case, buffers, config, failures, tag=f"call {step} {backend} ")
        if backend == "mega":
            got = outputs(buffers, case.cache)
            first = first or got
            changed = [name for name in got if not torch.equal(got[name], first[name])]
            if changed:
                failures.append(f"call {step} differs from the first mega call in {changed}")
        del plan, runner
    results.record("mega / mega_v0 alternation q=8 kv=32769", failures)


def run_variants(results, device, rank, context):
    """Strided page tensors, non-default scales and the wait-deadline build."""
    scales = AttentionConfig(sm_scale=0.07, k_dequant_scale=1.5, v_dequant_scale=0.75,
                             ki_dequant_scale=1.25)
    for name, page_pad, q_len, kv_len, config in (
        ("strided pages q=8 kv=8192", 4096, 8, 8192, AttentionConfig()),
        ("scales q=8 kv=131073", 0, 8, 131073, scales),
        ("wait_timeout_s=10 q=7 kv=32769", 0, 7, 32769, AttentionConfig(wait_timeout_s=10.0)),
    ):
        case = Case(device, 5557 + page_pad + rank * 100003, q_len, kv_len, page_pad=page_pad)
        buffers = fx.make_buffers(device)
        runner, plan = case.prepare(context, buffers, config=config)
        run_once(plan)
        failures = []
        check_outputs(case, buffers, config, failures)
        results.record(name, failures)
        del plan, runner, case


def run_rejections(results, device, rank, context):
    """Operands outside the contract fail in prepare() instead of reaching the kernel."""
    case = Case(device, 3301 + rank * 100003, 8, 2048)
    runner = create_attention_runner(weights=case.weights, tp_context=context, backend="mega")
    buffers = fx.make_buffers(device)
    bound = dict(q_len=8, layer_input=case.layer_input, positions=case.positions,
                 slot_mapping=case.slot_mapping, cos_sin_cache=case.cos_sin, cache=case.cache,
                 buffers=buffers, plan_info=case.plan_info)
    cache, short_table = case.cache, case.cache.kv_indices[:, :8].contiguous()
    changes = {
        "int32 positions": dict(positions=case.positions.int()),
        "BF16 K cache": dict(
            cache=dataclasses.replace(cache, k=cache.k.view(torch.bfloat16))),
        "a KV length past the page table": dict(
            cache=dataclasses.replace(cache, kv_indices=short_table)),
        "a short output_scale": dict(
            buffers=dataclasses.replace(buffers, output_scale=buffers.output_scale[:4096])),
        "the residual output aliasing the input": dict(
            buffers=dataclasses.replace(buffers, attention_residual=case.layer_input)),
    }
    failures = []
    for name, change in changes.items():
        try:
            runner.prepare(**{**bound, **change})
        except ValueError:
            continue
        failures.append(f"{name} was accepted")
    results.record("contract rejections", failures)
    del runner, case


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="every fourth matrix case only")
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    rank = int(os.environ["RANK"])
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("gloo")
    assert dist.get_world_size() == WORLD
    # With peer mappings the kernel scores a long request context-parallel over the four ranks.
    context = create_attention_tp_context(
        backend="mega", group_id=f"attn-mega-test-{os.environ['MASTER_PORT']}", peer_mappings=True
    )
    plain_context = create_attention_tp_context(
        backend="mega", group_id=f"attn-mega-plain-{os.environ['MASTER_PORT']}"
    )
    config = AttentionConfig()
    results = Results(rank)
    try:
        run_matrix(results, device, rank, context, config, MATRIX[::4] if args.quick else MATRIX)
        determinism = DETERMINISM[:1] if args.quick else DETERMINISM
        run_determinism(results, device, rank, context, determinism)
        run_graph(results, device, rank, context, config)
        run_alternation(results, device, rank, context, config)
        run_variants(results, device, rank, context)
        run_context_parallel(results, device, rank, context, plain_context, config)
        run_rejections(results, device, rank, context)
    finally:
        torch.cuda.synchronize()
        dist.barrier()
        plain_context.close()
        context.close()
    if rank == 0:
        print("PASS" if not results.failed else f"FAIL: {results.failed}", flush=True)
    dist.destroy_process_group()
    assert not results.failed, results.failed


if __name__ == "__main__":
    main()
