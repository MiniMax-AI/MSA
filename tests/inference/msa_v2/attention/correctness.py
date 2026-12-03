"""Independent full-output oracles and shared correctness checks for the CLI."""

import threading
import time
from contextlib import contextmanager

import torch


@contextmanager
def fp32_matmul():
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


def dequantize(packed, scale):
    """E2M1 x per-16 E4M3 scale, then the public E4M3 MMA input rounding."""
    if scale is None:
        return packed.float()
    lut = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6],
        device=packed.device,
        dtype=torch.float16,
    )
    nibbles = torch.stack((packed & 15, packed >> 4), dim=-1).long()
    values = lut[nibbles].flatten(-2)
    values = values.reshape(*scale.shape, 16) * scale.half().unsqueeze(-1)
    return values.flatten(-2).to(torch.float8_e4m3fn).float()


def gather_tokens(inputs, batch, positions):
    """Read through the actual page table, independently of the flat adapter."""
    physical = inputs["pages"][batch, positions // 128].long() * 128 + positions % 128
    source = inputs["paged_kv"]
    packed = source.view(torch.uint8).reshape(-1, source.shape[-1])[physical]
    scale = inputs["paged_scale"]
    if scale is None:
        packed = packed.view(source.dtype)
    else:
        scale = (
            scale.view(torch.uint8)
            .reshape(-1, scale.shape[-1])[physical]
            .view(scale.dtype)
        )
    return dequantize(packed, scale)


def attention_reference(inputs):
    """All heads/queries, FP32 QK/softmax/PV; no P or output rounding in oracle.

    Input dequantization is part of the format contract. Every MSA path is
    checked against this oracle using v1's elementwise tolerances.
    """
    q = inputs["q"]
    result = torch.empty((*q.shape[:2], 192), device=q.device, dtype=torch.float32)
    lse = torch.empty(q.shape[:2], device=q.device, dtype=torch.float32)
    offsets = torch.arange(16, device=q.device)
    slots = torch.arange(128, device=q.device)
    base = 0
    with fp32_matmul():
        for batch, (qlen, klen) in enumerate(zip(inputs["qs"], inputs["ks"])):
            for start in range(0, qlen, 32):
                stop = min(qlen, start + 32)
                rows = slice(base + start, base + stop)
                positions = (
                    inputs["indices"][0, rows].long()[..., None] * 16 + offsets
                ).flatten(1)
                live = (
                    slots[None, :] < inputs["lengths"][0, rows, None]
                ).repeat_interleave(16, -1)
                causal = klen - qlen + torch.arange(start, stop, device=q.device)
                valid = (
                    live
                    & (positions >= 0)
                    & (positions < klen)
                    & (positions <= causal[:, None])
                )
                selected = gather_tokens(inputs, batch, positions.clamp(0, klen - 1))
                scores = (
                    torch.bmm(q[rows].float(), selected.transpose(1, 2))
                    * inputs["sm_scale"]
                )
                scores.masked_fill_(~valid[:, None, :], -torch.inf)
                lse[rows] = torch.logsumexp(scores, dim=-1)
                empty = ~valid.any(-1)
                scores[empty] = 0
                probabilities = torch.softmax(scores, dim=-1)
                probabilities[empty] = 0
                result[rows] = torch.bmm(probabilities, selected[..., 64:])
            base += qlen
    return result, lse


def error_metrics(actual, expected):
    if actual.shape != expected.shape:
        raise AssertionError(
            f"output shape {actual.shape} != reference {expected.shape}"
        )
    if not bool(torch.isfinite(actual).all() & torch.isfinite(expected).all()):
        raise AssertionError("output/reference contains NaN or Inf")
    a, b = actual.float().flatten(), expected.float().flatten()
    delta = a - b
    aa, bb = a.square().sum(dtype=torch.float64), b.square().sum(dtype=torch.float64)
    cosine = (
        ((a * b).sum(dtype=torch.float64) / (aa * bb).sqrt()).item()
        if aa > 0 and bb > 0
        else float(torch.equal(a, b))
    )
    return {
        "rmse": delta.square().mean(dtype=torch.float64).sqrt().item(),
        "max_abs": delta.abs().max().item(),
        "cosine": cosine,
    }


def check_attention(actual, expected, workload, *, precision="q8kv8"):
    metrics = error_metrics(actual, expected)
    atol, rtol = (
        (0.05, 0.05)
        if workload == "decode"
        else (0.03, 0.03 if precision == "q8kv4" else 0.1)
    )
    close = bool(
        (actual.float().sub(expected).abs() <= atol + rtol * expected.abs()).all()
    )
    passed = close and (workload != "decode" or metrics["cosine"] >= 0.999)
    return dict(metrics, passed=passed, atol=atol, rtol=rtol)


def check_run(run, out, reference, *, workload, full, on_timeout, precision="q8kv8"):
    """Snapshot before buffer reuse, then check eager and graph repeats in full."""

    def synchronize():
        watchdog = threading.Timer(30, on_timeout)
        watchdog.daemon = True
        watchdog.start()
        try:
            torch.cuda.synchronize()
        finally:
            watchdog.cancel()
            watchdog.join()

    start = time.perf_counter()
    run()  # First call may compile; the watchdog bounds execution, not compilation.
    synchronize()
    first_seconds = time.perf_counter() - start
    tensors = (out,)
    snapshots = tuple(t.clone() for t in tensors)
    lse = getattr(run, "lse", None)
    lse_snapshot = lse.clone() if lse is not None else None
    result = check_attention(snapshots[0], reference[0], workload, precision=precision)
    repeat_snapshots = snapshots
    if lse_snapshot is not None:
        expected = reference[1]
        torch.testing.assert_close(lse_snapshot, expected, atol=0.003, rtol=0.003)
        result["lse_max_abs"] = (lse_snapshot - expected).abs().max().item()
    if full:
        for _ in range(2):
            for tensor in tensors:
                tensor.fill_(float("nan"))
            run()
            synchronize()
            assert all(torch.equal(a, b) for a, b in zip(tensors, repeat_snapshots)), (
                "eager output changed on buffer reuse"
            )
            if lse_snapshot is not None:
                assert torch.equal(run.lse, lse_snapshot), "LSE changed on buffer reuse"
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        for tensor in tensors:
            tensor.fill_(float("nan"))
        graph.replay()
        synchronize()
        assert all(torch.equal(a, b) for a, b in zip(tensors, repeat_snapshots)), (
            "graph output differs from eager snapshot"
        )
        if lse_snapshot is not None:
            assert torch.equal(run.lse, lse_snapshot), (
                "graph LSE differs from eager snapshot"
            )
    result.update(repeat_checks=3 if full else 0, first_call_seconds=first_seconds)
    return result
