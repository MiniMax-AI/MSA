"""Gates of the multi-request expert-major MoE layer run on its own (one 8-GPU node, torchrun, one rank per GPU).

The layer is fed by the test predecessor (``moe_feed``: request table, epoch / use-count advance, the attention
all-gather records, the X-ready arrivals) on the MoE-only context of the test extension; every rank runs the same
calls. Gates (``--gate``):

* ``accuracy``  as the single-request stack's MoE check (the staged golden: evaluated with the kernel's
  rs / h / a_s and its top-4 selection; every row of hidden / output / aux within MOE_MAX_REL (2e-3) relative L2; the
  same rows against the golden from the inputs alone, route flips and ulps reported only): N x
  routing {bias0, zipf, dense} x expert kind {nvfp4, mxfp8}; a single last layer (two calls) and a middle layer
  followed by a last layer (chain_out = True, then chain_out = False); aux = output; rows >= N of every output
  untouched. On a segment root a layer of MXFP8 routed experts with a shared expert is a refusal case (the launch
  returns cudaErrorNotSupported). ``--detail`` adds the two-level quantization-point diagnostics (reported, never a
  verdict).
* ``replay-agreement``  the eight ranks hold the same route_ids / residual_out / hidden / output; graph == eager;
  three replays bit for bit.
* ``poison``  poisoning (patterns 0x7FFFFFFF, 0xFFC0FFC0, 0, -1 = each arena's last epoch) after the plan and before
  every call: outputs equal the unpoisoned call's, rows >= N and the token-major arena tails unchanged.
* ``n-evolution``  N evolution on one context (64, 16, 16, 64, 512, 16, then eight random N), every step against the
  golden.
* ``use-count-control`` the use-count negative control: ``moe_feed(mode=1)`` with B = 2, 3, 2 must stall the B = 3
  call (the collective 30 s watchdog decides); the counters are probed, the report written, and the process exits
  non-zero with the stalled kernel still resident (see the report's ``gpu_state``).
* ``late-rank0``  rank-0 late start: a hog kernel ahead of the MoE kernel on rank 0 only (k SMs held for T_ov, or k
  CTAs streaming the bytes of a long-context index read); correct, no stall, MoE windows of ranks 0 / 1 and rank 0's
  OWNER start.
* ``rank-delay``  a delay injected on one rank (0 or 3): correct, no stall.
* ``copy-vs-root`` (a segment copy only) the copy against the whole-range root (``moe``, a second test extension and
  MoE-only context in the same process) on the same layer and inputs: N x {nvfp4 bias0, mxfp8 dense} x the gate-up
  input scale {1, 32} (the RMS norm weight times the scale, a power of two: the same codes, every gate / up sum times the
  scale, so the activation's sigmoid sees arguments up to some 100 in magnitude); route ids equal, residual_out equal
  bit for bit, the fraction of the kernels' own rs, routed activations h and shared activation a_s that differ from the
  root's, and the output rows' relative L2 to the root's, within COPY_FACTOR x the fixed copies' maxima
  (COPY_FIXED_MAX; ulp distances reported).
* ``fixed-dump`` fixed-seed layers and inputs (``fixed_dump_layer``), every rank's hidden / output / residual_out /
  route_ids saved to DIR/fixed-dump/<case>_r<rank>.pt for comparing another build of the layer offline (reported, not
  a gate).

``--kernel-root moe_b<min>_<max>`` runs the gates on a segment's instances: every gate's N list is restricted to the
segment's range 8 min .. 8 max plus its two ends and its middle (a call outside the range traps in the kernel);
n-evolution then evolves over the segment's range and use-count-control needs B = 2 and 3 (the kernel root or
moe_b2_4).

Every kernel call is bounded by a 30 s watchdog whose verdict is taken collectively (MIN over the ranks on a CPU
group, so that it works while a GPU is stalled); a decision that changes the number of calls is never rank-local.

    torchrun --standalone --nproc-per-node=8 -m tests.inference.high_tps.msa_v2.tp7_batch_moe_check \\
        --gate accuracy --quick --out DIR
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import math
import os
import random
import threading
import time
import traceback
from functools import partial
from pathlib import Path

import torch
import torch.distributed as dist

from tests.inference.high_tps.msa_v2 import tp7_batch_moe_reference as ref
from tests.inference.high_tps.msa_v2.tp7_batch_fixtures import Watchdog

logger = logging.getLogger("tp7_batch_moe_check")
WORLD = 8
H = ref.HIDDEN
GRID = 148
EPOCH_WORDS_BYTES = 1024  # one request count's per-CTA use-count words
REPLAY_DEADLINE_S = 30.0
CASE_DEADLINE_S = 1800.0
GATES = ("accuracy", "replay-agreement", "poison", "n-evolution", "late-rank0", "rank-delay", "copy-vs-root",
         "fixed-dump")
POISON_PATTERNS = (0x7FFFFFFF, 0xFFC0FFC0, 0x00000000, -1)
SENTINEL_BF16 = 0x7FA5  # a NaN payload no kernel store produces
SENTINEL_ID = -7
OUTPUT_KEYS = ("route_ids", "residual_out", "hidden_states", "output")
USE_COUNT_TOKENS = [16, 24, 16]  # B = 2, 3, 2
USE_COUNT_BACKSTOP_S = 600.0
NSPLIT_PITCH = 3600  # the split-major BF16 router rows
HBUF_ROW_BYTES = 1280  # a compact h row
HOG_SMEM_BYTES = 229376
KI_US_PER_LAYER_PER_MP = 2.9  # rank 0's index read per layer per 1M history rows (us)
HBM_READ_BYTES_PER_S = 7.0e12


# ============================================================================================ cases
def case_layer(kind: str, routing: str, n: int, rank: int, device, shared: str = "auto", salt: int = 0):
    """(weights, [inputs of call 0, call 1], expected ids or None) of a seeded case. kind nvfp4: 384 NVFP4 experts
    with the MXFP8 shared expert; kind mxfp8: 384 MXFP8 experts with the shared expert, or for routing dense the
    dense-FFN form (four experts; ``shared`` "none" by default, "zero" an all-zero shared expert). Routing bias0:
    the seeded router with the bias zeroed; zipf: a designed Zipf(0.8) routing; dense: router zero, bias 1 on 0..3."""

    if kind == "nvfp4":
        seed = 9701 + 17 * n + {"bias0": 0, "zipf": 5, "dense": 7}[routing] + salt
        w = ref.make_nvfp4_weights(device, seed, rank, per_expert_scale=True)
    elif routing == "dense":
        seed = 9801 + 17 * n + salt
        w = ref.make_dense_weights(device, seed, rank, shared="zero" if shared == "zero" else "none")
    else:
        seed = 9801 + 17 * n + {"bias0": 3, "zipf": 5}[routing] + salt
        w = ref.make_mxfp8_weights(device, seed, rank)
    inputs = [ref.make_inputs(device, 9301 + seed, n), ref.make_inputs(device, 9311 + seed, n)]
    expect = None
    if routing == "bias0":
        ref.route_bias0(w)
    elif routing == "dense":
        ref.route_dense(w)
        expect = torch.arange(4, device=device).repeat(n, 1)
    elif routing == "zipf":
        n_rows = ref.norm_rows(inputs[0][0], inputs[0][1], w["norm_weight"])[2]
        expect = ref.design_route(w, n_rows, ref.zipf_sets(n, seed))
        inputs = [inputs[0], inputs[0]]  # the designed routing holds for these rows
    else:
        raise ValueError(routing)
    return w, inputs, expect


FIXED_DUMP_CASES = ("nvfp4_bias0", "nvfp4_zipf", "dense_zero", "dense_none")
FIXED_DUMP_TOKENS = (8, 16, 64, 128, 512)


def fixed_dump_layer(name: str, n: int, rank: int, device):
    """The fixed-seed cases of fixed-dump: (kind, weights, inputs)."""

    if name.startswith("nvfp4_"):
        w, inputs, _ = case_layer("nvfp4", name.split("_")[1], n, rank, device, salt=40000)
        return "nvfp4", w, inputs
    w, inputs, _ = case_layer("mxfp8", "dense", n, rank, device, shared=name.split("_")[1], salt=40000)
    return "mxfp8", w, inputs


def token_range(kernel_root: str) -> tuple[int, int]:
    """The token counts N the MoE instances of ``kernel_root`` serve: the kernel root every request count (B = 1 ..
    64), a segment copy moe_b<min>_<max> its segment's B."""

    from inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_batch import segments

    if kernel_root == "moe":
        return 8, 8 * segments.MAX_REQUESTS
    for s in segments.SEGMENTS:
        if f"moe_{s.name}" == kernel_root:
            return 8 * s.b_min, 8 * s.b_max
    raise ValueError(f"no MoE kernel root {kernel_root!r}")


def hog_read_bytes(sum_p_m: float, k: int) -> int:
    """Bytes of the HBM hog for a history of sum_p_m million rows: the index read time per layer at the HBM rate,
    split evenly over the k CTAs in 16-B vectors."""

    b = int(sum_p_m * KI_US_PER_LAYER_PER_MP * 1e-6 * HBM_READ_BYTES_PER_S)
    return b - b % (16 * max(k, 1))


# ============================================================================================ harness
class Harness:
    def __init__(self, args) -> None:
        self.args = args
        local = int(os.environ["LOCAL_RANK"])
        self.device = torch.device("cuda", local)
        torch.cuda.set_device(self.device)
        dist.init_process_group("nccl", device_id=self.device)
        self.rank = dist.get_rank()
        if dist.get_world_size() != WORLD:
            raise SystemExit(f"the MoE gates run on {WORLD} ranks")
        self.cpu = dist.new_group(backend="gloo")
        torch.set_float32_matmul_precision("highest")
        try:
            from tests.inference.high_tps.msa_v2.tp7_batch_moe_ext import (
                load_moe_test_extension,
            )
        except ImportError:
            from tp7_batch_moe_ext import load_moe_test_extension
        t0 = time.time()
        root = getattr(args, "kernel_root", "moe")
        self.n_range = token_range(root)
        self.root = root
        self.segment = root != "moe"
        self.ext = load_moe_test_extension(self.device, root)
        self.log(f"extension ready in {time.time() - t0:.1f} s")
        self.lay = dict(self.ext.MOE_ARENA)
        self.ctx = self.ext.moe_only_open(self.rank, WORLD, self.device.index)
        self.wd = Watchdog()
        self.out = Path(args.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.gate = ""
        self.traced = False

    def other_root(self, root: str) -> "Harness":
        """A view of this harness on the instances of another kernel root: its own test extension and MoE-only context
        (the same process groups, watchdog and output directory)."""

        try:
            from tests.inference.high_tps.msa_v2.tp7_batch_moe_ext import (
                load_moe_test_extension,
            )
        except ImportError:
            from tp7_batch_moe_ext import load_moe_test_extension
        view = copy.copy(self)
        view.root = root
        view.ext = load_moe_test_extension(self.device, root)
        view.lay = dict(view.ext.MOE_ARENA)
        view.ctx = view.ext.moe_only_open(self.rank, WORLD, self.device.index)
        view.n_range, view.segment, view.traced = token_range(root), root != "moe", False
        return view

    def log(self, msg: str) -> None:
        if self.rank == 0:
            print(msg, flush=True)

    def within(self, tokens) -> list[int]:
        """A gate's N list for these instances: unchanged on the kernel root; on a segment copy the listed N inside
        its range, the range's two ends and its middle."""
        if not self.segment:
            return list(tokens)
        lo, hi = self.n_range
        return sorted({n for n in tokens if lo <= n <= hi} | {lo, (lo + hi) // 16 * 8, hi})

    # ---- collective decisions --------------------------------------------------------------------
    def agree(self, flag: bool) -> bool:
        t = torch.tensor([1 if flag else 0], dtype=torch.int64)
        dist.all_reduce(t, op=dist.ReduceOp.MIN, group=self.cpu)
        return bool(t.item())

    def gather_cpu(self, obj):
        rows = [None] * WORLD
        dist.all_gather_object(rows, obj, group=self.cpu)
        return rows

    def wait(self, seconds: float = REPLAY_DEADLINE_S) -> bool:
        ev = torch.cuda.Event()
        ev.record()
        t0 = time.monotonic()
        while not ev.query():
            if time.monotonic() - t0 > seconds:
                return False
            time.sleep(0.0005)
        return True

    def bounded(self, label: str, b: int, expect_hang: bool = False) -> bool:
        """The collective watchdog of the calls just issued: True when every rank finished in time; a stall ends
        the process (exit 124) after the hang report unless ``expect_hang``."""

        ok = self.agree(self.wait())
        if ok:
            return True
        probe = self.probe(b)
        rows = self.gather_cpu({"rank": self.rank, "probe": probe})
        if expect_hang:
            self.hang_rows = rows
            return False
        if self.rank == 0:
            rep = {"gate": self.gate, "status": "HANG", "label": label, "probes": rows}
            (self.out / f"{self.gate}.json").write_text(json.dumps(rep, indent=1))
            print(f"RESULT {self.gate} FAIL hang in {label} (probes in {self.gate}.json)", flush=True)
            for r in rows:
                print(f"HANG rank {r['rank']}: {json.dumps(r['probe'])[:400]}", flush=True)
        os._exit(124)

    def probe(self, b: int) -> dict:
        """Counters, epoch / use-count words and trace stamps of a stalled call, copied on non-blocking streams."""

        lay, ext, ctx = self.lay, self.ext, self.ctx
        ep = ext.moe_arena_probe(ctx, lay["epoch"], GRID * 4).view(torch.int32)
        epb = ext.moe_arena_probe(ctx, lay["epoch_b"] + (b - 1) * EPOCH_WORDS_BYTES, GRID * 4).view(torch.int32)
        cs = ext.moe_arena_probe(ctx, lay["counters"] + (b - 1) * lay["counter_set_bytes"],
                                 lay["counter_set_bytes"]).view(torch.int32).view(-1, lay["counter_line"] // 4)
        lines = {i: int(cs[i, 0]) for i in list(range(32)) + list(range(64, 96)) if int(cs[i, 0]) != 0}
        xr = ext.ia_arena_probe(ctx, lay["ia_counters"] + (b - 1) * lay["ia_counter_set_bytes"]
                                + lay["ia_xready_line"] * lay["ia_counter_line"], 4).view(torch.int32)
        out = {"B": b, "epoch_words": sorted(set(ep.tolist()))[:8], "use_count_words": sorted(set(epb.tolist()))[:8],
               "counter_lines": lines, "x_ready_line": int(xr[0])}
        if self.traced:
            side = torch.cuda.Stream(device=self.device)
            host = torch.empty((GRID, 32), dtype=torch.int64, pin_memory=True)
            with torch.cuda.stream(side):
                host.copy_(self.ctx["trace"], non_blocking=True)
            side.synchronize()
            groups: dict = {}
            for c in range(GRID):
                stamps = tuple(i for i in range(11) if int(host[c, i]) != 0)
                groups.setdefault(stamps, []).append(c)
            out["stamps"] = {",".join(ref.STAMP_NAMES[i] for i in k) or "none": v[:8] + [len(v)]
                             for k, v in groups.items()}
        return out

    # ---- layers and calls ------------------------------------------------------------------------
    def plan(self, kind: str, w: dict) -> dict:
        ext, ctx = self.ext, self.ctx
        args = (ctx["moe_arenas"], ctx["ia_arena"], self.rank, WORLD, self.device.index)
        if kind == "nvfp4":
            return ext.plan_moe_nvfp4(*args, *(w[k] for k in ref.NVFP4_KEYS))
        return ext.plan_moe(*args, *(w[k] for k in ref.MXFP8_KEYS))

    def buffers(self, rows: int) -> dict:
        bf = {"dtype": torch.bfloat16, "device": self.device}
        out = {k: torch.empty((rows, H), **bf) for k in ("hidden_states", "residual_out", "output", "aux")}
        out["route_ids"] = torch.empty((rows, 4), dtype=torch.int32, device=self.device)
        self.fill_sentinel(out)
        return out

    @staticmethod
    def fill_sentinel(out: dict) -> None:
        for k in ("hidden_states", "residual_out", "output", "aux"):
            out[k].view(torch.int16).fill_(SENTINEL_BF16)
        out["route_ids"].fill_(SENTINEL_ID)

    def rows_of(self, inp: tuple[torch.Tensor, torch.Tensor], rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        """attn_out / residual of ``rows`` rows: the call's tokens first, the rest filled with other values."""

        n = inp[0].shape[0]
        if rows == n:
            return inp[0].contiguous(), inp[1].contiguous()
        a = torch.full((rows, H), 3.0, dtype=torch.bfloat16, device=self.device)
        r = torch.full((rows, H), -5.0, dtype=torch.bfloat16, device=self.device)
        a[:n], r[:n] = inp[0], inp[1]
        return a, r

    def args_of(self, state: dict, attn: torch.Tensor, res: torch.Tensor, out: dict) -> bytes:
        return self.ext.moe_args(state, self.ctx["requests"], attn, res, out["hidden_states"], out["residual_out"],
                                 out["output"], out["route_ids"])

    def issue(self, m_b: bytes, attn: torch.Tensor, n: int, chain_out: bool, aux=None, trace: bool = False,
              delay_ns: int = 0, mode: int = 0, hog: dict | None = None) -> None:
        self.ext.moe_feed(self.ctx, attn, n, mode)
        if hog is not None and self.rank == 0 and hog["k"] > 0:
            self.ext.moe_hog_launch(hog["k"], hog.get("smem", HOG_SMEM_BYTES), hog.get("spin_ns", 0), hog.get("src"),
                                    hog.get("bytes", 0), self.device.index, True)
        self.traced = self.traced or trace
        self.ext.moe_launch_ex(m_b, chain_out, True, self.device.index, aux, self.ctx["trace"] if trace else None,
                               delay_ns)

    # ---- kernel intermediates ----------------------------------------------------------------------
    def read(self, off: int, nbytes: int) -> torch.Tensor:
        return self.ext.moe_arena_read(self.ctx, off, nbytes)

    def epoch(self) -> int:
        return int(self.read(self.lay["epoch"], 4).view(torch.int32)[0])

    def has_router_records(self, kind: str, shared: bool) -> bool:
        """Whether the call's kernel writes router partial records: every expert-major call does; a segment root runs
        the dense-FFN form (MXFP8 experts, no shared expert) on its dense-FFN kernel, which evaluates no router."""

        return not (self.segment and kind == "mxfp8" and not shared)

    def images(self, n: int, kind: str, shared: bool) -> ref.KernelImages:
        lay = self.lay
        rs, rs_ep, same = ref.decode_norm_rs(self.read(lay["norm_rs"], n * lay["norm_rs_tok"]).view(n, -1))
        ids, wts, r_ep = ref.decode_route(self.read(lay["route"], n * ref.ROUTE_TOK_BYTES).view(n, -1))
        stride = lay["act_routed_stride"]
        h, tags = ref.decode_h_records(self.read(lay["act_routed"], n * 4 * stride).view(n, 4, stride))
        img = ref.KernelImages(
            epoch=self.epoch(), rs=rs, rs_epochs=rs_ep, rs_replicas_equal=same,
            xq_codes=ref.decode_xq_pitched(self.read(lay["b_xq_pitched"], n * ref.XQ_PITCH).view(n, -1)),
            xq_scales=self.read(lay["xq_scales"], n * (H // 32)).view(n, -1),
            route_ids=ids, route_w=wts, route_epochs=r_ep, h=h, h_tags=tags,
            router_partials=ref.decode_router_partials(
                self.read(lay["router_part"], n * ref.ROUTER_SPLITS * ref.EXPERTS * 8).view(n, -1))
            if self.has_router_records(kind, shared) else None)
        if kind == "nvfp4":
            img.xq4_codes, img.xq4_sf, img.xq4_s = ref.decode_xq4(
                self.read(lay["xq4"], n * lay["xq4_stride"]).view(n, -1))
        if shared:
            img.a_s = ref.decode_act(self.read(lay["act"], n * ref.F_SLICE * 2).view(n, -1))
            blocks = (n + ref.CHUNK_TOKENS - 1) // ref.CHUNK_TOKENS
            raw = self.read(lay["b_shqb"], blocks * ref.QMX_BYTES).view(blocks, -1)
            parts = [ref.decode_qmx_image(raw[b], min(ref.CHUNK_TOKENS, n - b * ref.CHUNK_TOKENS))
                     for b in range(blocks)]
            img.a_s_image = (torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts]))
        if bool((ids < ref.EXPERTS).all()) and bool((ids >= 0).all()):
            img.h_image = self.h_image(n, kind, ids)
        return img

    def h_image(self, n: int, kind: str, ids: torch.Tensor) -> dict | None:
        """The routed Down images per (token, selection), placed through the expert table of the call's route."""

        table = ref.build_table(ids)
        if not ref.table_within_caps(table):
            return None
        lay = self.lay
        pad_zero = True
        if kind == "nvfp4":
            g = table.gbase[-1]
            raw = self.read(lay["b_dnimg"], g * ref.DN_IMG_BYTES).view(g, -1).cpu()
            codes = torch.zeros(n, 4, ref.F_SLICE // 2, dtype=torch.uint8)
            scales = torch.zeros(n, 4, ref.F_SLICE // 16, dtype=torch.uint8)
            groups = table.groups
            if self.root == "moe_b5_8":
                # This segment allocates an expert's image slots when its first route entry appears.
                groups = sorted(groups, key=lambda group: (table.lst[table.eoff[group[1]]], group[2]))
            for gid, (_, _e, _q, cnt, npad, list0) in enumerate(groups):
                c, s = ref.decode_group_image(raw[gid], npad, self.root == "moe_b9_16")
                for j in range(cnt):
                    t, sel = table.entry_of(list0 + j)
                    codes[t, sel], scales[t, sel] = c[j], s[j]
                pad_zero &= int(c[cnt:].sum()) == 0 and int(s[cnt:].sum()) == 0
            img = {"codes": codes, "scales": scales}
        else:
            c_total = table.cbase[-1]
            raw = self.read(lay["b_dnimg"], c_total * ref.QMX_BYTES).view(c_total, -1).cpu()
            codes = torch.zeros(n, 4, ref.F_SLICE, dtype=torch.uint8)
            scales = torch.zeros(n, 4, ref.F_SLICE // 32, dtype=torch.int64)
            for cid, _e, _c, cnt, list0 in table.chunks:
                c, s = ref.decode_qmx_image(raw[cid], ref.CHUNK_TOKENS)
                for j in range(cnt):
                    t, sel = table.entry_of(list0 + j)
                    codes[t, sel], scales[t, sel] = c[j], s[j]
                pad_zero &= int(c[cnt:].sum()) == 0 and bool((s[cnt:] == 0x0040).all())
            img = {"codes": codes, "scales": scales}
        img = {k: v.to(self.device) for k, v in img.items()}
        img["pad_rows_zero"] = pad_zero
        return img

    # ---- one call against the golden -----------------------------------------------------------------
    def check_call(self, tag: str, kind: str, w: dict, inp, out: dict, n: int, rows: int, chain_out: bool,
                   aux: torch.Tensor | None, expect: torch.Tensor | None) -> ref.Report:
        """The call just completed against the end-to-end golden (collective: the golden's cross-rank sums), plus
        the functional checks (route_ids == the route records, aux == output, rows >= N untouched); with
        ``--detail`` the two-level diagnostics as stats only."""

        shared = ref.has_shared(w)
        rep = ref.Report()
        img = self.images(n, kind, shared)
        valid = bool((img.route_ids >= 0).all()) and bool((img.route_ids < ref.EXPERTS).all())
        if not self.agree(valid):
            rep.fail(f"{tag}: route records out of range on some rank; golden skipped")
            return rep
        cols = slice(self.rank * ref.OWNER_ROWS, (self.rank + 1) * ref.OWNER_ROWS) if chain_out else None
        rep.merge(ref.record_tags(img), f"{tag} ")
        top4 = {"route_ids": img.route_ids}
        gate_sub = ref.single_request_substitutes(img, shared)
        golden = ref.moe_golden(inp[0], inp[1], w, kind, kernel=gate_sub)
        rep.merge(ref.end_to_end(golden, out, img.route_ids, columns=cols, aux=aux), f"{tag} ")
        # BF16 router gate: check the split partials against the exact dot products
        # of its own n rows (the golden with the kernel's rs)
        if img.router_partials is not None:
            rep.merge(ref.router_logit_gate(golden, img), f"{tag} ")
        else:
            rep.stats[f"{tag} router_logit_gate"] = "n/a: dense-FFN kernel (no router; route records checked)"
        if kind == "nvfp4":
            if img.h_image is None:
                rep.fail(f"{tag}: missing routed Down image")
            else:
                expected = ref.h_down_images(img.h, kind, w["down_input_global"], img.route_ids)
                for field, value in expected.items():
                    if not torch.equal(value, img.h_image[field]):
                        rep.fail(f"{tag}: Down image {field} differs from static NVFP4 encoding")
        # reported only: the same rows against the golden from the inputs (the kernel's top-4 selection)
        e2e = ref.end_to_end(ref.moe_golden(inp[0], inp[1], w, kind, kernel=top4), out, img.route_ids,
                             columns=cols, aux=aux)
        rep.stats.update({f"{tag} e2e {k}": v for k, v in e2e.stats.items() if k in ("hidden_states", "output", "aux")})
        rid = out["route_ids"][:n].to(img.route_ids.device)
        if not torch.equal(rid.long(), img.route_ids.long()):
            rep.fail(f"{tag}: route_ids differ from the kernel's route records")
        if aux is not None:
            c = cols if cols is not None else slice(None)
            if not ref.bit_equal(aux[:n, c], out["output"][:n, c]):
                rep.fail(f"{tag}: aux differs from output")
        if self.args.detail:
            diag = ref.moe_golden(inp[0], inp[1], w, kind, kernel=ref.kernel_substitutes(img, shared))
            d = ref.level1(diag, img, w, kind)  # repeats record_tags (already in rep)
            d.merge(ref.level2(diag, out, columns=cols, aux=aux, tag=tag))
            rep.stats.update({f"{tag} detail {k}": v for k, v in d.stats.items()})
            rep.points.update({f"{tag} detail {k}": v for k, v in d.points.items()})
            rep.stats[f"{tag} detail findings"] = d.failures[:16]
        if expect is not None and not torch.equal(torch.sort(golden["route_ids_c"], -1).values,
                                                  torch.sort(expect.to(golden["route_ids_c"].device), -1).values):
            rep.fail(f"{tag}: the designed routing did not take effect")
        rep.merge(self.untouched(out, n, rows, cols, aux), f"{tag} ")
        rep.stats[f"{tag} distinct_experts"] = int(torch.unique(img.route_ids).numel())
        return rep

    def untouched(self, out: dict, n: int, rows: int, cols: slice | None, aux) -> ref.Report:
        rep = ref.Report()
        keys = ["hidden_states", "residual_out", "output", "route_ids"] + (["aux"] if aux is not None else [])
        for k in keys:
            t = out[k]
            tail = t[n:rows]
            want = SENTINEL_ID if k == "route_ids" else SENTINEL_BF16
            view = tail if k == "route_ids" else tail.view(torch.int16)
            if tail.numel() and not bool((view == want).all()):
                rep.fail(f"{k}: rows >= N were written")
        if cols is not None:
            for k in ("hidden_states", "output"):
                outside = torch.ones(H, dtype=torch.bool, device=self.device)
                outside[cols] = False
                if not bool((out[k][:n, outside].view(torch.int16) == SENTINEL_BF16).all()):
                    rep.fail(f"{k}: a layer without TAIL wrote outside its owner slice")
        if aux is None and not bool((out["aux"].view(torch.int16) == SENTINEL_BF16).all()):
            rep.fail("aux was written although no capture row was passed")
        return rep

    # ---- case bookkeeping ---------------------------------------------------------------------------
    def run_case(self, results: dict, name: str, body) -> bool:
        """Runs body() -> Report on every rank under the case deadline; gathers failures; returns False when the
        gate must stop (an exception on any rank)."""

        t0 = time.time()
        rep, err = ref.Report(), None
        with self.wd.bounded(CASE_DEADLINE_S, f"{self.gate} {name}"):
            try:
                rep = body()
            except Exception as exc:  # noqa: BLE001 (reported, then collectively decided)
                err = f"{type(exc).__name__}: {exc}"
                rep.fail(f"exception: {err}")
                logger.error("rank %d %s: %s", self.rank, name, traceback.format_exc())
        cont = self.agree(err is None)
        rows = self.gather_cpu((rep.failures, rep.stats, rep.points, rep.cells[:64]))
        fails = [f"rank {r}: {f}" for r, (fl, _, _, _) in enumerate(rows) for f in fl]
        cells = [dict(c, rank=r) for r, (_, _, _, cl) in enumerate(rows) for c in cl]
        sec = round(time.time() - t0, 1)
        results["cases"][name] = {"failures": fails, "stats_rank0": rows[0][1], "points_rank0": rows[0][2],
                                  "cells": cells[:256], "seconds": sec}
        if self.rank == 0:
            pts = rows[0][2]
            flips = {k: f"{v['flips']}/{v['certified']}" for k, v in pts.items() if v["flips"]}
            print(f"CASE {self.gate} {name}: {'PASS' if not fails else 'FAIL'} ({sec} s)"
                  + (f" flips/certified {flips}" if flips else ""), flush=True)
            for f in fails[:6]:
                print("  " + f[:300], flush=True)
        return cont

    def finish(self, results: dict, summary: str = "") -> bool:
        fails = sum(len(c["failures"]) for c in results["cases"].values())
        ok = bool(results["cases"]) and fails == 0 and not results.get("aborted")  # a gate that ran no case fails
        results["status"] = "PASS" if ok else "FAIL"
        if self.rank == 0:
            (self.out / f"{self.gate}.json").write_text(json.dumps(results, indent=1, default=str))
            print(f"RESULT {self.gate} {'PASS' if ok else 'FAIL'} {len(results['cases'])} cases, {fails} failures"
                  + (f"; {summary}" if summary else ""), flush=True)
        return ok


# ============================================================================================ gates
def run_gate(hx: Harness, results: dict, cases) -> bool:
    """Runs (name, body) cases in order; stops the gate when a case raised on any rank."""

    for name, body in cases:
        if not hx.run_case(results, name, body):
            results["aborted"] = name
            return False
        torch.cuda.empty_cache()
    return True


# ---- accuracy ----------------------------------------------------------------------------------------------
def gate_accuracy(hx: Harness) -> bool:
    a = hx.args
    if a.quick:
        tokens, combos = [16, 64, 512], [("nvfp4", "bias0"), ("mxfp8", "dense")]
    else:
        tokens = [16, 24, 64, 72, 128, 136, 256, 264, 512]
        combos = [(k, r) for k in ("nvfp4", "mxfp8") for r in ("bias0", "zipf", "dense")]
    tokens = hx.within(tokens)
    if a.tokens:
        tokens = [int(x) for x in a.tokens.split(",")]
        lo, hi = hx.n_range
        if any(not lo <= n <= hi or n % 8 for n in tokens):
            raise SystemExit(f"--tokens: N must be multiples of 8 in {lo} .. {hi} for these instances")
    results = {"gate": "accuracy", "cases": {}}
    # a segment root has no instance for MXFP8 routed experts with a shared expert: those layers are refusal cases
    refused = [(k, r) for k, r in combos if hx.segment and k == "mxfp8" and r != "dense"]
    if hx.segment and not refused:
        refused = [("mxfp8", "bias0")]
    cases = [(f"{kind}_{routing}_n{n}_{mode}", partial(accuracy_case, hx, kind, routing, n, mode))
             for kind, routing in combos if (kind, routing) not in refused for n in tokens
             for mode in ("single", "chain")]
    cases += [(f"{kind}_{routing}_n{tokens[0]}_refused", partial(accuracy_refused, hx, kind, routing, tokens[0]))
              for kind, routing in refused]
    run_gate(hx, results, cases)
    return hx.finish(results)


def accuracy_refused(hx: Harness, kind: str, routing: str, n: int) -> ref.Report:
    """A layer the segment root has no instance for (MXFP8 routed experts with a shared expert): the launch returns
    cudaErrorNotSupported and starts no kernel (no predecessor is fed, so the arenas keep their state)."""

    rep = ref.Report()
    rows = min(n + 8, ref.TOKEN_CAPACITY)
    w, inputs, _ = case_layer(kind, routing, n, hx.rank, hx.device)
    state = hx.plan(kind, w)
    try:
        out = hx.buffers(rows)
        attn, res = hx.rows_of(inputs[0], rows)
        try:
            hx.ext.moe_launch_ex(hx.args_of(state, attn, res, out), False, True, hx.device.index, None, None, 0)
            rep.fail("the segment root launched MXFP8 routed experts with a shared expert")
        except RuntimeError as exc:
            if "not supported" not in str(exc):
                rep.fail(f"refused with another error: {exc}")
        torch.cuda.synchronize(hx.device)
    finally:
        hx.ext.close_moe(state)
    return rep


def accuracy_case(hx: Harness, kind: str, routing: str, n: int, mode: str) -> ref.Report:
    rep = ref.Report()
    rows = min(n + 8, ref.TOKEN_CAPACITY)
    w, inputs, expect = case_layer(kind, routing, n, hx.rank, hx.device)
    state = hx.plan(kind, w)
    try:
        if mode == "single":
            for k, inp in enumerate(inputs):
                out = hx.buffers(rows)
                attn, res = hx.rows_of(inp, rows)
                hx.issue(hx.args_of(state, attn, res, out), attn, n, False, aux=out["aux"])
                hx.bounded(f"accuracy {kind} {routing} n{n} call {k}", n // 8)
                rep.merge(hx.check_call(f"L{k}", kind, w, inp, out, n, rows, False, out["aux"], expect))
            return rep
        # chain: a middle layer (chain_out) alone, then the middle layer followed by a last layer
        wb, inputs_b, expect_b = case_layer(kind, routing, n, hx.rank, hx.device, salt=50000)
        state_b = hx.plan(kind, wb)
        try:
            out_a = hx.buffers(rows)
            attn_a, res_a = hx.rows_of(inputs[0], rows)
            hx.issue(hx.args_of(state, attn_a, res_a, out_a), attn_a, n, True)
            hx.bounded(f"accuracy {kind} {routing} n{n} middle", n // 8)
            rep.merge(hx.check_call("mid", kind, w, inputs[0], out_a, n, rows, True, None, expect))
            out_a2, out_b = hx.buffers(rows), hx.buffers(rows)
            attn_b, res_b = hx.rows_of(inputs_b[1], rows)
            hx.issue(hx.args_of(state, attn_a, res_a, out_a2), attn_a, n, True)
            hx.issue(hx.args_of(state_b, attn_b, res_b, out_b), attn_b, n, False, aux=out_b["aux"])
            hx.bounded(f"accuracy {kind} {routing} n{n} middle+last", n // 8)
            for key in OUTPUT_KEYS:
                if not ref.bit_equal(out_a2[key], out_a[key]):
                    rep.fail(f"mid: {key} of the chained middle layer differs from the lone call")
            rep.merge(hx.check_call("last", kind, wb, inputs_b[1], out_b, n, rows, False, out_b["aux"], expect_b))
        finally:
            hx.ext.close_moe(state_b)
        return rep
    finally:
        hx.ext.close_moe(state)


# ---- copy-vs-root ----------------------------------------------------------------------------------------------
COPY_SCALES = (1, 32)  # gate-up input scales of the copy-vs-root cases
COPY_HIST = (0.0, 1.0, 4.0, 16.0, 64.0, 256.0, math.inf)  # FP32-ulp bins of the elements off (reported)
COPY_FACTOR = 3.0  # a case's bound: COPY_FACTOR x the fixed copies' maximum below
# The fixed copies' maxima over the --quick N list and the eight ranks, per (segment copy, case kind x scale): the
# fraction of rs / h / a_s elements that differ from the root's at all (a_s None: no shared expert) and the relative L2
# of the output rows to the root's. The expert-major NVFP4 activations h equal the root's bit for bit; the dense-FFN
# kernel's h and some copies' shared a_s sum in their own K order, so a few elements differ, near-zero ones by many
# ulps. An activation evaluated with __expf / __fdividef (the 9..16 copy's routed h) or ex2.approx / div.approx (the
# 17..32 and 33..64 copies' dense-FFN h) in place of the root's sigmoid exceeds these bounds on every rank: 2 .. 107
# routed h elements per case, 42 .. 75 % of the dense-FFN h elements.
COPY_FIXED_MAX: dict[tuple[str, str], dict[str, float | None]] = {
    ("moe_b2_4", "nvfp4_bias0_x1"): {"rs": 0.0, "h": 0.0, "a_s": 0.0, "rel_l2": 0.0},
    ("moe_b2_4", "nvfp4_bias0_x32"): {"rs": 0.0, "h": 0.0, "a_s": 0.0, "rel_l2": 0.0},
    ("moe_b2_4", "mxfp8_dense_x1"): {"rs": 0.0, "h": 0.000765, "a_s": None, "rel_l2": 0.00036},
    ("moe_b2_4", "mxfp8_dense_x32"): {"rs": 0.0, "h": 0.00107, "a_s": None, "rel_l2": 0.000417},
    ("moe_b5_8", "nvfp4_bias0_x1"): {"rs": 0.0, "h": 0.0, "a_s": 0.0, "rel_l2": 0.0},
    ("moe_b5_8", "nvfp4_bias0_x32"): {"rs": 0.0, "h": 0.0, "a_s": 0.0, "rel_l2": 0.0},
    ("moe_b5_8", "mxfp8_dense_x1"): {"rs": 0.0, "h": 0.000659, "a_s": None, "rel_l2": 0.000391},
    ("moe_b5_8", "mxfp8_dense_x32"): {"rs": 0.0, "h": 0.000898, "a_s": None, "rel_l2": 0.000299},
    ("moe_b9_16", "nvfp4_bias0_x1"): {"rs": 0.0, "h": 0.0, "a_s": 0.000282, "rel_l2": 0.00022},
    ("moe_b9_16", "nvfp4_bias0_x32"): {"rs": 0.0, "h": 0.0, "a_s": 0.000342, "rel_l2": 0.000114},
    ("moe_b9_16", "mxfp8_dense_x1"): {"rs": 0.0, "h": 0.000662, "a_s": None, "rel_l2": 0.000283},
    ("moe_b9_16", "mxfp8_dense_x32"): {"rs": 0.0, "h": 0.000884, "a_s": None, "rel_l2": 0.000375},
    ("moe_b17_32", "nvfp4_bias0_x1"): {"rs": 0.0, "h": 0.0, "a_s": 0.0, "rel_l2": 0.0},
    ("moe_b17_32", "nvfp4_bias0_x32"): {"rs": 0.0, "h": 0.0, "a_s": 0.0, "rel_l2": 0.0},
    ("moe_b17_32", "mxfp8_dense_x1"): {"rs": 0.0, "h": 0.000645, "a_s": None, "rel_l2": 0.000326},
    ("moe_b17_32", "mxfp8_dense_x32"): {"rs": 0.0, "h": 0.00084, "a_s": None, "rel_l2": 0.000348},
    ("moe_b33_64", "nvfp4_bias0_x1"): {"rs": 0.0, "h": 0.0, "a_s": 0.000195, "rel_l2": 0.000203},
    ("moe_b33_64", "nvfp4_bias0_x32"): {"rs": 0.0, "h": 0.0, "a_s": 0.000231, "rel_l2": 0.000132},
    ("moe_b33_64", "mxfp8_dense_x1"): {"rs": 0.0, "h": 0.000712, "a_s": None, "rel_l2": 0.000393},
    ("moe_b33_64", "mxfp8_dense_x32"): {"rs": 0.0, "h": 0.00104, "a_s": None, "rel_l2": 0.000416},
}


def bf16_ulps_off(got: torch.Tensor, want: torch.Tensor) -> torch.Tensor:
    """|got - want| in BF16 ulps of ``want`` (FP64; an element equal to its reference is 0, also at zero)."""

    d = (got.double() - want.double()).abs()
    return torch.where(d == 0, torch.zeros_like(d), d / ref.ulp_bf16(want))


def copy_root_report(copy_run: dict, root_run: dict, fixed_max: dict | None) -> ref.Report:
    """One case's copy against the root: ``*_run`` = {"route_ids", "rs", "h", "a_s" (or None), "rows": {output key:
    rows}}, the kernels' own intermediates and outputs of the same layer and inputs; ``fixed_max`` the case's
    COPY_FIXED_MAX entry (None: reported only). Route ids equal and residual_out equal bit for bit; the fraction of
    rs / h / a_s elements off the root and the output rows' relative L2 within COPY_FACTOR x the fixed maxima."""

    rep = ref.Report()
    if not torch.equal(copy_run["route_ids"].long().cpu(), root_run["route_ids"].long().cpu()):
        rep.fail("route ids differ from the root's")
        return rep
    for key in ("rs", "h", "a_s"):
        if root_run[key] is None:
            continue
        ulps = bf16_ulps_off(copy_run[key], root_run[key])
        off = int((ulps > 0).sum())
        rep.stats[f"{key}_off"] = off
        rep.stats[f"{key}_elements"] = int(ulps.numel())
        rep.stats[f"{key}_max_ulps"] = float(ulps.max()) if ulps.numel() else 0.0
        f32 = (copy_run[key].double() - root_run[key].double()).abs() / ref.ulp_f32(root_run[key])
        rep.stats[f"{key}_max_f32_ulps"] = float(f32.max()) if f32.numel() else 0.0
        rep.stats[f"{key}_f32_ulp_hist"] = {f"<={e:g}": int(((f32 > lo) & (f32 <= e)).sum())
                                             for lo, e in zip(COPY_HIST[:-1], COPY_HIST[1:])}
        bound = None if fixed_max is None or fixed_max.get(key) is None else COPY_FACTOR * fixed_max[key]
        if bound is not None and off > bound * ulps.numel():
            rep.fail(f"{key}: {off} of {ulps.numel()} elements off the root's (bound {bound:.3g} of them)")
    rel = {}
    for key in ("hidden_states", "output"):
        a, b = copy_run["rows"][key].double(), root_run["rows"][key].double()
        rel[key] = float((a - b).norm() / b.norm().clamp_min(1e-300))
        rep.stats[f"{key}_rel_l2"] = rel[key]
    if fixed_max is not None and max(rel.values()) > COPY_FACTOR * fixed_max["rel_l2"]:
        rep.fail(f"output rows {max(rel.values()):.3g} relative L2 to the root's "
                 f"(bound {COPY_FACTOR * fixed_max['rel_l2']:.3g})")
    rep.stats["residual_out_equal"] = ref.bit_equal(copy_run["rows"]["residual_out"], root_run["rows"]["residual_out"])
    if not rep.stats["residual_out_equal"]:
        rep.fail("residual_out differs from the root's")
    return rep


COPY_Z_BINS = (0.0, 1.0, 16.0, 256.0, 1024.0, 7168.0, 65536.0, 1048576.0, math.inf)  # |copy - root| / (M 2^-24)
COPY_DETAIL_CELLS = 64  # differing elements listed per case, rank and kind (--detail)


def _abs_sums(golden: dict, w: dict, kind: str, sel: torch.Tensor, f: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Sum |x_k w_k| of every routed gate / up sum of the golden's route (FP64 [N, 4, f] each), on the golden's
    quantized activations and dequantized weights (the operands of its gate64 / up64)."""

    n = sel.shape[0]
    sg_ = torch.zeros(n, ref.TOP_EXPERTS, f, dtype=torch.float64, device=sel.device)
    su_ = torch.zeros_like(sg_)
    if kind == "nvfp4":
        xa = ref.nvfp4_decode_rows(golden["xq4_codes"], golden["xq4_sf"]).double().abs()
        g1 = 1.0 / w["gate_up_global"].float()
    else:
        xa = ref.mx_decode(golden["xq_codes"], golden["xq_scales"]).double().abs()
    for e in torch.unique(sel.reshape(-1)).tolist():
        tok, slot = (sel == e).nonzero(as_tuple=True)
        if kind == "nvfp4":
            wgu = ref.nvfp4_dequant_weight(w["gate_up_fp4"][e], w["gate_up_fp4_scales"][e]).double().abs()
            acc = (xa[tok] @ wgu.T) * (golden["xq4_s"][tok].view(-1, 1) * g1[e]).double().abs()
        else:
            acc = xa[tok] @ ref.mx_dequant_weight(w["gate_up"][e], w["gate_up_scales"][e]).double().abs().T
        sg_[tok, slot], su_[tok, slot] = acc[:, :f], acc[:, f:]
    return sg_, su_


def _bf16_neighbours(v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(RN to BF16, its BF16 neighbour toward zero, its neighbour away from zero) of FP64 values, as FP32 (the
    neighbour toward zero of a BF16 zero is the zero)."""

    rn = v.float().bfloat16().float()
    bits = rn.view(torch.int32)
    mag = bits & 0x7FFFFFFF
    tz = torch.where(mag > 0, bits - 0x10000, bits).view(torch.float32)
    away = (bits + 0x10000).view(torch.float32)
    return rn, tz, away


def _sum_choice(v: torch.Tensor, gate64: torch.Tensor, up64: torch.Tensor, s_gate: torch.Tensor, s_up: torch.Tensor,
                out_bf16: bool) -> dict:
    """Which BF16 neighbours of the exact gate / up sums (RN, toward zero, away from zero) reproduce the activation
    values ``v`` best through the FP32 SwiGLU (and BF16 rounding when ``out_bf16``): per sum the counts of each choice,
    the residual of the best fit in FP32 ulps, and for a choice off RN the distance of the exact sum past the BF16
    midpoint it crossed over the sum's |terms| (the least relative error of the instance's sum that explains it)."""

    cand_g, cand_u = _bf16_neighbours(gate64), _bf16_neighbours(up64)
    best, res = None, None
    for i, gb in enumerate(cand_g):
        for j, ub in enumerate(cand_u):
            hv = ref.swiglu_f32(gb, ub)
            if out_bf16:
                hv = hv.bfloat16().float()
            d = (hv.double() - v.double()).abs()
            code = torch.full_like(d, 3 * i + j, dtype=torch.int64)
            if best is None:
                best, res = code, d
            else:
                take = d < res
                best, res = torch.where(take, code, best), torch.where(take, d, res)
    out = {"fit_max_f32_ulps": float((res / ref.ulp_f32(v.double().abs().clamp_min(2.0 ** -126))).max())}
    names = ("rn", "toward_zero", "away")
    k = float(ref.HIDDEN)
    explained = {"rn": torch.ones_like(res, dtype=torch.bool), "rn_sqrt": torch.ones_like(res, dtype=torch.bool)}
    for which, idx, exact, cand, mag in (("gate", best // 3, gate64, cand_g, s_gate), ("up", best % 3, up64, cand_u, s_up)):
        out[which] = {n: int((idx == k).sum()) for k, n in enumerate(names)}
        for k, n in ((1, "toward_zero"), (2, "away")):
            sel = idx == k
            if bool(sel.any()):
                mid = (cand[0][sel].double() + cand[k][sel].double()) / 2
                past = (exact[sel] - mid).abs() / mag[sel].clamp_min(1e-300)
                out[which][f"{n}_past_mid_over_s_max"] = float(past.max())
                out[which][f"{n}_past_mid_over_s_median"] = float(past.median())
                for name, scale in (("rn", k), ("rn_sqrt", math.sqrt(k))):
                    ok = explained[name].clone()
                    ok[sel] &= past <= scale * 2.0 ** -24
                    explained[name] = ok
    # an element is explained by RN order noise of the sums when every sum off its RN rounding lies within
    # eps = K 2^-24 (or sqrt(K) 2^-24) of the crossed midpoint, in units of its |terms|
    out.update({f"explained_{name}": float(e.double().mean()) for name, e in explained.items()})
    return out


def copy_root_detail(h_c: torch.Tensor, h_r: torch.Tensor, gate64: torch.Tensor, up64: torch.Tensor,
                     s_gate: torch.Tensor, s_up: torch.Tensor, exact: torch.Tensor, out_bf16: bool) -> dict:
    """Report-only analysis of the elements where the copy's activation differs from the root's: the golden's exact
    FP64 gate / up sums ``gate64`` / ``up64`` and their sums of |terms| ``s_gate`` / ``s_up`` (same shape as the
    activations), the golden's activation ``exact`` (its contract rounding of the exact sums), ``out_bf16`` whether the
    activation is stored as BF16 (a_s, NVFP4 h). Per differing element M = |dh/dgate| s_gate + |dh/dup| s_up (the
    first-order size of a change of the sums' FP32 rounding); reported: the histogram of |copy - root| / (M 2^-24)
    against n = K = 7168 terms; per instance the BF16 roundings of the gate / up sums that reproduce its values
    (_sum_choice: RN of the exact sum, its neighbour toward zero or away, and how far past the crossed midpoint the
    exact sum lies over its |terms|); the signed error and RMS of copy and root against SwiGLU64 and the golden's
    activation, in units of M 2^-24, and the fraction of each pointing toward zero; the first COPY_DETAIL_CELLS
    elements."""

    diff = h_c.float() != h_r.float()
    out: dict = {"differing": int(diff.sum()), "elements": int(diff.numel())}
    if not out["differing"]:
        return out
    idx = diff.nonzero()
    g, u, sg_, su_ = gate64[diff], up64[diff], s_gate[diff], s_up[diff]
    c, r, ex = h_c.double()[diff], h_r.double()[diff], exact.double()[diff]
    truth = ref.swiglu64(g, u)
    dg, du = ref.swiglu_grad64(g, u)
    unit = (dg * sg_ + du * su_) * 2.0 ** -24
    z = (c - r).abs() / unit.clamp_min(1e-300)
    out["z_hist"] = {f"<={e:g}": int(((z > lo) & (z <= e)).sum()) for lo, e in zip(COPY_Z_BINS[:-1], COPY_Z_BINS[1:])}
    out["z_max"] = float(z.max())
    for name, ref_v in (("swiglu64", truth), ("golden", ex)):
        for who, v in (("copy", c), ("root", r)):
            e = (v - ref_v) / unit.clamp_min(1e-300)
            out[f"{who}_vs_{name}_mean"] = float(e.mean())
            out[f"{who}_vs_{name}_rms"] = float(e.pow(2).mean().sqrt())
            nz = ref_v != 0
            out[f"{who}_vs_{name}_toward_zero"] = float(((v - ref_v)[nz] * ref_v[nz].sign() < 0).double().mean()) \
                if bool(nz.any()) else 0.0
            out[f"{who}_equals_{name}"] = int((v == ref_v).sum())
    out["copy_sums"] = _sum_choice(c, g, u, sg_, su_, out_bf16)
    out["root_sums"] = _sum_choice(r, g, u, sg_, su_, out_bf16)
    out["cells"] = [{"at": idx[i].tolist(), "copy": float(c[i]), "root": float(r[i]), "swiglu64": float(truth[i]),
                     "golden": float(ex[i]), "gate64": float(g[i]), "up64": float(u[i]), "s_gate": float(sg_[i]),
                     "s_up": float(su_[i]), "z": float(z[i])} for i in range(min(COPY_DETAIL_CELLS, len(c)))]
    return out


def gate_copy_vs_root(hx: Harness) -> bool:
    if not hx.segment:
        raise SystemExit("copy-vs-root compares a segment copy with the root: --kernel-root moe_b<min>_<max>")
    root = hx.other_root("moe")
    try:
        tokens = hx.within([16, 64, 512] if hx.args.quick else [16, 24, 64, 72, 128, 136, 256, 264, 512])
        results = {"gate": "copy-vs-root", "cases": {}}
        cases = [(f"{kind}_{routing}_n{n}_x{scale}", partial(copy_vs_root_case, hx, root, kind, routing, n, scale))
                 for kind, routing in (("nvfp4", "bias0"), ("mxfp8", "dense")) for scale in COPY_SCALES
                 for n in tokens]
        run_gate(hx, results, cases)
        return hx.finish(results)
    finally:
        root.ext.moe_only_close(root.ctx)


def copy_vs_root_case(hx: Harness, root: Harness, kind: str, routing: str, n: int, scale: int) -> ref.Report:
    """The layer of (kind, routing, n) with its RMS norm weight times ``scale`` on the copy, then on the root (each a
    single last-layer call on its own context), compared by copy_root_report (collective: every rank's statistics are
    gathered into the report)."""

    rows = min(n + 8, ref.TOKEN_CAPACITY)
    w, inputs, _ = case_layer(kind, routing, n, hx.rank, hx.device)
    w["norm_weight"] = (w["norm_weight"].float() * scale).to(w["norm_weight"].dtype)
    shared = ref.has_shared(w)
    runs = {}
    for name, inst in (("copy", hx), ("root", root)):
        state = inst.plan(kind, w)
        try:
            out = inst.buffers(rows)
            attn, res = inst.rows_of(inputs[0], rows)
            inst.issue(inst.args_of(state, attn, res, out), attn, n, False, aux=out["aux"])
            inst.bounded(f"copy-vs-root {name} {kind} {routing} n{n} x{scale}", n // 8)
            img = inst.images(n, kind, shared)
            runs[name] = {"route_ids": img.route_ids, "rs": img.rs, "h": img.h, "a_s": img.a_s if shared else None,
                          "rows": {k: out[k][:n].clone() for k in OUTPUT_KEYS}}
        finally:
            inst.ext.close_moe(state)
    fixed_max = COPY_FIXED_MAX.get((hx.args.kernel_root, f"{kind}_{routing}_x{scale}"))
    rep = copy_root_report(runs["copy"], runs["root"], fixed_max)
    if hx.args.detail:
        # report only (collective: the golden's cross-rank sums), on the root's rs and route
        golden = ref.moe_golden(inputs[0][0], inputs[0][1], w, kind,
                                kernel={"rs": runs["root"]["rs"], "route_ids": runs["root"]["route_ids"]})
        f = golden["gate64"].shape[-1]
        s_gate, s_up = _abs_sums(golden, w, kind, runs["root"]["route_ids"].to(hx.device), f)
        detail = {"h": copy_root_detail(runs["copy"]["h"].to(hx.device), runs["root"]["h"].to(hx.device),
                                        golden["gate64"], golden["up64"], s_gate, s_up, golden["h_exact"],
                                        kind == "nvfp4")}
        if shared:
            xq = ref.mx_decode(golden["xq_codes"], golden["xq_scales"]).double().abs()
            wgu_s = ref.mx_dequant_weight(w["sh_gate_up"], w["sh_gate_up_scales"]).double().abs()
            s_s = xq @ wgu_s.T
            fs = golden["sh_gate64"].shape[-1]
            detail["a_s"] = copy_root_detail(runs["copy"]["a_s"].to(hx.device), runs["root"]["a_s"].to(hx.device),
                                             golden["sh_gate64"], golden["sh_up64"], s_s[:, :fs], s_s[:, fs:],
                                             golden["a_s_exact"], True)
        rep.stats["detail"] = detail
    rep.stats["per_rank"] = hx.gather_cpu(dict(rep.stats))  # the bounds hold for every rank's slice
    return rep


# ---- replay-agreement ----------------------------------------------------------------------------------------------
def _digests(out: dict, n: int) -> tuple:
    return tuple(hashlib.sha256(out[k][:n].contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()[:24]
                 for k in OUTPUT_KEYS)


def gate_replay_agreement(hx: Harness) -> bool:
    tokens = hx.within([16, 64, 512] if hx.args.quick else [16, 64, 136, 512])
    results = {"gate": "replay-agreement", "cases": {}}
    cases = [(f"{kind}_{routing}_n{n}", partial(replay_agreement_case, hx, kind, routing, n))
             for kind, routing in (("nvfp4", "bias0"), ("mxfp8", "dense"), ("nvfp4", "zipf")) for n in tokens]
    run_gate(hx, results, cases)
    return hx.finish(results)


def replay_agreement_case(hx: Harness, kind: str, routing: str, n: int) -> ref.Report:
    rep = ref.Report()
    w, inputs, _ = case_layer(kind, routing, n, hx.rank, hx.device)
    state = hx.plan(kind, w)
    try:
        attn, res = hx.rows_of(inputs[0], n)
        eager = hx.buffers(n)
        hx.issue(hx.args_of(state, attn, res, eager), attn, n, False)
        hx.bounded(f"replay-agreement {kind} {routing} n{n} eager", n // 8)
        ds = hx.gather_cpu(_digests(eager, n))
        for i, key in enumerate(OUTPUT_KEYS):
            if len({d[i] for d in ds}) != 1:
                rep.fail(f"ranks hold different {key}")
        again = hx.buffers(n)
        hx.issue(hx.args_of(state, attn, res, again), attn, n, False)
        hx.bounded(f"replay-agreement {kind} {routing} n{n} eager again", n // 8)
        for key in OUTPUT_KEYS:
            if not ref.bit_equal(again[key], eager[key]):
                rep.fail(f"the second eager call differs in {key}")
        graph_out = hx.buffers(n)
        m_b = hx.args_of(state, attn, res, graph_out)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            hx.issue(m_b, attn, n, False)
        for r in range(3):
            hx.fill_sentinel(graph_out)
            graph.replay()
            hx.bounded(f"replay-agreement {kind} {routing} n{n} replay {r}", n // 8)
            for key in OUTPUT_KEYS:
                if not ref.bit_equal(graph_out[key], eager[key]):
                    rep.fail(f"replay {r}: {key} differs from eager")
        del graph
    finally:
        hx.ext.close_moe(state)
    return rep


# ---- poison ----------------------------------------------------------------------------------------------
def tail_ranges(lay: dict, n: int) -> list[tuple[str, int, int]]:
    """(name, offset, bytes) of the MoE arena bytes no call of N tokens may write: the token-major regions past N
    and the expert-major staging past N (split-major rows per split, list positions past 4 N, blocks past N / 64)."""

    cap = ref.TOKEN_CAPACITY
    per_tok = {"act_routed": 4 * lay["act_routed_stride"], "router_part": ref.ROUTER_SPLITS * ref.EXPERTS * 8,
               "norm_rs": lay["norm_rs_tok"], "xq": H, "xq_scales": H // 32, "act": ref.F_SLICE * 2,
               "xq4": lay["xq4_stride"], "route": ref.ROUTE_TOK_BYTES, "inbox2": lay["inbox2_tok"],
               "b_inbox1": lay["b_inbox1_tok"], "b_partial": 4 * H * 4, "b_sh_partial": H * 4, "b_n": H * 2,
               "b_xq_pitched": ref.XQ_PITCH}
    out = [(k, lay[k] + n * s, (cap - n) * s) for k, s in per_tok.items()]
    for s in range(ref.ROUTER_SPLITS):
        out.append((f"b_nsplit{s}", lay["b_nsplit"] + (s * cap + n) * NSPLIT_PITCH, (cap - n) * NSPLIT_PITCH))
    out.append(("b_hbuf", lay["b_hbuf"] + 4 * n * HBUF_ROW_BYTES, 4 * (cap - n) * HBUF_ROW_BYTES))
    blocks = (n + ref.CHUNK_TOKENS - 1) // ref.CHUNK_TOKENS
    out.append(("b_shqb", lay["b_shqb"] + blocks * ref.QMX_BYTES, (cap // ref.CHUNK_TOKENS - blocks) * ref.QMX_BYTES))
    return [r for r in out if r[2] > 0]


def gate_poison(hx: Harness) -> bool:
    tokens = hx.within([16, 512] if hx.args.quick else [16, 64, 512])
    results = {"gate": "poison", "cases": {}}
    cases = [(f"{kind}_{routing}_n{n}", partial(poison_case, hx, kind, routing, n))
             for kind, routing in (("nvfp4", "bias0"), ("mxfp8", "dense")) for n in tokens]
    run_gate(hx, results, cases)
    return hx.finish(results)


def poison_case(hx: Harness, kind: str, routing: str, n: int) -> ref.Report:
    rep = ref.Report()
    rows = ref.TOKEN_CAPACITY
    w, inputs, _ = case_layer(kind, routing, n, hx.rank, hx.device)
    state = hx.plan(kind, w)
    try:
        attn, res = hx.rows_of(inputs[0], rows)
        base = hx.buffers(rows)
        hx.issue(hx.args_of(state, attn, res, base), attn, n, False, aux=base["aux"])
        hx.bounded(f"poison {kind} n{n} unpoisoned", n // 8)
        rep.merge(hx.check_call("base", kind, w, inputs[0], base, n, rows, False, base["aux"], None))
        ranges = tail_ranges(hx.lay, n)
        for pattern in POISON_PATTERNS:
            tag = f"0x{pattern & 0xFFFFFFFF:08X}" if pattern >= 0 else "last_epoch"
            hx.ext.moe_poison(hx.ctx, pattern)
            tails = [hx.read(off, nb) for _, off, nb in ranges]
            out = hx.buffers(rows)
            hx.issue(hx.args_of(state, attn, res, out), attn, n, False, aux=out["aux"])
            hx.bounded(f"poison {kind} n{n} {tag}", n // 8)
            for key in (*OUTPUT_KEYS, "aux"):
                d = ref.bit_diff(out[key][:n], base[key][:n])
                if bool(d.any()):
                    rep.fail(f"{tag}: {key} differs from the unpoisoned call on {int(d.sum())} elements (tokens "
                             f"{d.reshape(n, -1).any(-1).nonzero().flatten()[:6].tolist()})")
            rep.merge(hx.untouched(out, n, rows, None, out["aux"]), f"{tag} ")
            changed = [nm for (nm, off, nb), before in zip(ranges, tails) if not torch.equal(hx.read(off, nb), before)]
            if changed:
                rep.fail(f"{tag}: arena bytes past N changed in {changed}")
            del tails
    finally:
        hx.ext.close_moe(state)
    return rep


# ---- n-evolution ----------------------------------------------------------------------------------------------
def n_evolution_sequence(quick: bool, n_range: tuple[int, int] | None = None) -> list[int]:
    """64, 16, 16, 64, 512, 16 (then eight random N); on a segment's range (lo, hi): hi, lo, lo, hi, the middle, lo
    (then eight random N of the range)."""
    lo, hi = n_range or (16, 512)
    seq = [64, 16, 16, 64, 512, 16] if n_range is None else [hi, lo, lo, hi, (lo + hi) // 16 * 8, lo]
    if not quick:
        rng = random.Random(5501)
        seq += [8 * rng.randrange(lo // 8, hi // 8 + 1) for _ in range(8)]
    return seq


def gate_n_evolution(hx: Harness) -> bool:
    results = {"gate": "n-evolution", "cases": {}}
    kinds = (("nvfp4", "bias0"),) if hx.args.quick else (("nvfp4", "bias0"), ("mxfp8", "dense"))
    seq = n_evolution_sequence(hx.args.quick, hx.n_range if hx.segment else None)
    for kind, routing in kinds:
        w, _, _ = case_layer(kind, routing, 64, hx.rank, hx.device, salt=60000)
        state = hx.plan(kind, w)
        try:
            cases = [(f"{kind}_{routing}_step{step}_n{n}", partial(n_evolution_step, hx, kind, w, state, step, n))
                     for step, n in enumerate(seq)]
            if not run_gate(hx, results, cases):
                break
        finally:
            hx.ext.close_moe(state)
    return hx.finish(results, f"sequence {seq}")


def n_evolution_step(hx: Harness, kind: str, w: dict, state: dict, step: int, n: int) -> ref.Report:
    rows = ref.TOKEN_CAPACITY
    inp = ref.make_inputs(hx.device, 7001 + 13 * step, n)
    attn, res = hx.rows_of(inp, rows)
    out = hx.buffers(rows)
    hx.issue(hx.args_of(state, attn, res, out), attn, n, False, aux=out["aux"])
    hx.bounded(f"n-evolution {kind} step {step} n{n}", n // 8)
    return hx.check_call(f"s{step}", kind, w, inp, out, n, rows, False, out["aux"], None)


def gate_use_count_control(hx: Harness) -> int:
    """The use-count negative control; returns the process exit code (3 when the kernel stalled: it stays resident
    until the process exits)."""

    hx.gate = "use-count-control"
    lo, hi = hx.n_range
    if not lo <= min(USE_COUNT_TOKENS) <= max(USE_COUNT_TOKENS) <= hi:
        raise SystemExit(f"use-count-control runs B = 2, 3, 2: instances serving N {lo} .. {hi} cannot take it")
    # a backstop for a rank that never reaches the collective verdict (the case watchdog would synchronize the
    # stalled stream on exit)
    backstop = threading.Timer(USE_COUNT_BACKSTOP_S, lambda: os._exit(124))
    backstop.daemon = True
    backstop.start()
    w, _, _ = case_layer("mxfp8", "dense", 16, hx.rank, hx.device, salt=70000)
    state = hx.plan("mxfp8", w)
    rep = {"gate": "use-count-control",
           "expected": "the B = 3 call stalls (the use count of B written as the epoch value)",
           "sequence_tokens": USE_COUNT_TOKENS, "calls": []}
    stalled_at = None
    for step, n in enumerate(USE_COUNT_TOKENS):
        inp = ref.make_inputs(hx.device, 7101 + step, n)
        attn, res = hx.rows_of(inp, n)
        out = hx.buffers(n)
        hx.issue(hx.args_of(state, attn, res, out), attn, n, False, trace=True, mode=1)
        ok = hx.bounded(f"use-count-control step {step}", n // 8, expect_hang=True)
        rep["calls"].append({"step": step, "tokens": n, "B": n // 8, "completed": ok})
        if not ok:
            stalled_at = step
            rep["probes"] = hx.hang_rows
            break
        hx.ext.moe_trace_dump(hx.ctx)
    rep["stalled_step"] = stalled_at
    rep["status"] = "PASS" if stalled_at == 1 else "FAIL"
    rep["gpu_state"] = ("the stalled MoE kernel is still resident on all eight GPUs when this process exits; the exit "
                        "destroys the CUDA contexts, which ends it; confirm with nvidia-smi that no compute process "
                        "remains on the eight GPUs (reset them if one does) before the next run"
                        if stalled_at is not None else "no stall: the GPUs are idle")
    if hx.rank == 0:
        (hx.out / "use-count-control.json").write_text(json.dumps(rep, indent=1, default=str))
        print(f"RESULT use-count-control {rep['status']} stalled at step {stalled_at} (expected 1: B 2 -> 3); probes "
              "in use-count-control.json", flush=True)
    if stalled_at is not None:
        return 3
    backstop.cancel()
    hx.ext.close_moe(state)
    return 1


# ---- late-rank0 / rank-delay ---------------------------------------------------------------------------------------
def trace_summary(tr: torch.Tensor) -> dict:
    """Phase stamps of one call on one rank (us after the rank's first entry stamp; stamp i = the end of phase i on
    a CTA): per phase the median / max over the CTAs, the MoE window (first entry to the last OWNER / TAIL end) and
    the OWNER start (the first CTA past FIN)."""

    s = tr[:, :len(ref.STAMP_NAMES)].to(torch.int64)
    live = s[:, 0] > 0
    if not bool(live.any()):
        return {"entry_ns": 0, "window_us": float("nan"), "owner_start_us": float("nan"), "ctas": 0}
    t0 = int(s[live, 0].min())

    def col(i):
        v = s[:, i]
        return (v[v > 0] - t0).double() / 1e3

    out = {"entry_ns": t0, "ctas": int(live.sum())}
    for i, name in enumerate(ref.STAMP_NAMES):
        v = col(i)
        if v.numel():
            out[name] = (round(v.median().item(), 2), round(v.max().item(), 2))
    ends = torch.cat([col(9), col(10)])
    out["window_us"] = round(ends.max().item(), 2) if ends.numel() else float("nan")
    fin = col(8)
    out["owner_start_us"] = round(fin.min().item(), 2) if fin.numel() else float("nan")
    out["fin_end_us"] = round(fin.max().item(), 2) if fin.numel() else float("nan")
    return out


class FixedLayer:
    """One planned NVFP4 bias0 layer of N tokens and its golden-checked baseline outputs (late-rank0 / rank-delay)."""

    def __init__(self, hx: Harness, n: int) -> None:
        self.hx, self.n = hx, n
        self.w, inputs, _ = case_layer("nvfp4", "bias0", n, hx.rank, hx.device)
        self.inp = inputs[0]
        self.state = hx.plan("nvfp4", self.w)
        self.attn, self.res = hx.rows_of(self.inp, n)
        self.base = hx.buffers(n)

    def call(self, out: dict, label: str, trace: bool = False, delay_ns: int = 0, hog: dict | None = None) -> None:
        hx = self.hx
        hx.issue(hx.args_of(self.state, self.attn, self.res, out), self.attn, self.n, False, trace=trace,
                 delay_ns=delay_ns, hog=hog)
        hx.bounded(label, self.n // 8)

    def baseline(self) -> ref.Report:
        self.call(self.base, f"{self.hx.gate} n{self.n} baseline")
        return self.hx.check_call("base", "nvfp4", self.w, self.inp, self.base, self.n, self.n, False, None, None)

    def same_as_base(self, out: dict, why: str) -> ref.Report:
        rep = ref.Report()
        for key in OUTPUT_KEYS:
            if not ref.bit_equal(out[key], self.base[key]):
                rep.fail(f"{key} differs from the call without {why}")
        return rep

    def close(self) -> None:
        self.hx.ext.close_moe(self.state)


def gate_late_rank0(hx: Harness) -> bool:
    ks, tovs, sum_ps = ([0, 36], [50], [8]) if hx.args.quick else ([0, 12, 20, 36, 64], [10, 50, 200], [1, 8, 64])
    results = {"gate": "late-rank0", "cases": {}, "windows": [], "params": {
        "hog_smem_bytes": HOG_SMEM_BYTES, "ki_us_per_layer_per_mrow": KI_US_PER_LAYER_PER_MP,
        "hbm_read_bytes_per_s": HBM_READ_BYTES_PER_S, "bytes_per_mrow": hog_read_bytes(1, 1)}}
    src = None
    if hx.rank == 0:
        src = torch.ones(hog_read_bytes(max(sum_ps), 1) + 4096, dtype=torch.uint8, device=hx.device)
    arms = [{"arm": "smem", "k": 0, "spin_ns": 0}]
    arms += [{"arm": "smem", "k": k, "t_ov_us": t, "spin_ns": t * 1000} for k in ks if k for t in tovs]
    arms += [{"arm": "hbm", "k": k, "sum_p_m": p, "bytes": hog_read_bytes(p, k), "src": src} for k in ks if k
             for p in sum_ps]
    for n in hx.within((16, 64, 512)):
        layer = FixedLayer(hx, n)
        try:
            cases = [(f"n{n}_baseline", layer.baseline)]
            for arm in arms:
                label = (f"n{n}_{arm['arm']}_k{arm['k']}" + (f"_tov{arm['t_ov_us']}" if "t_ov_us" in arm else "")
                         + (f"_P{arm['sum_p_m']}M" if "sum_p_m" in arm else ""))
                cases.append((label, partial(late_rank0_arm, hx, layer, arm, label, results["windows"])))
            if not run_gate(hx, results, cases):
                break
        finally:
            layer.close()
    if hx.rank == 0:
        for wv in results["windows"]:
            print(f"WINDOW {wv['case']}: rank0 {wv['rank0']['window_us']} us (OWNER start "
                  f"{wv['rank0']['owner_start_us']}) rank1 {wv['rank1']['window_us']} us; delta "
                  f"{wv['rank0_minus_rank1_window_us']} us", flush=True)
    return hx.finish(results)


def late_rank0_arm(hx: Harness, layer: FixedLayer, arm: dict, label: str, windows: list) -> ref.Report:
    out = hx.buffers(layer.n)
    hx.ext.moe_trace_dump(hx.ctx)
    layer.call(out, f"late-rank0 {label}", trace=True, hog=arm)
    rep = layer.same_as_base(out, "the hog")
    rows = hx.gather_cpu(trace_summary(hx.ext.moe_trace_dump(hx.ctx).cpu()))
    win = {"case": label, "tokens": layer.n, **{k: v for k, v in arm.items() if k != "src"},
           "rank0": rows[0], "rank1": rows[1],
           "rank0_minus_rank1_window_us": round(rows[0]["window_us"] - rows[1]["window_us"], 2),
           "entry_offset_rank0_rank1_us": round((rows[0]["entry_ns"] - rows[1]["entry_ns"]) / 1e3, 2)}
    rep.stats["window"] = win
    windows.append(win)
    return rep


def gate_rank_delay(hx: Harness) -> bool:
    tokens, delays = ([16, 512], [20000]) if hx.args.quick else ([16, 64, 512], [2000, 20000, 200000])
    tokens = hx.within(tokens)
    results = {"gate": "rank-delay", "cases": {}}
    for n in tokens:
        layer = FixedLayer(hx, n)
        try:
            cases = [(f"n{n}_baseline", layer.baseline)]
            cases += [(f"n{n}_rank{victim}_delay{d}ns", partial(rank_delay_arm, hx, layer, victim, d))
                      for victim in (0, 3) for d in delays]
            if not run_gate(hx, results, cases):
                break
        finally:
            layer.close()
    return hx.finish(results)


def rank_delay_arm(hx: Harness, layer: FixedLayer, victim: int, delay_ns: int) -> ref.Report:
    out = hx.buffers(layer.n)
    layer.call(out, f"rank-delay n{layer.n} rank {victim} delay {delay_ns}",
               delay_ns=delay_ns if hx.rank == victim else 0)
    return layer.same_as_base(out, "the delay")


# ---- fixed-dump --------------------------------------------------------------------------------
def gate_fixed_dump(hx: Harness) -> bool:
    results = {"gate": "fixed-dump", "cases": {}}
    d = hx.out / "fixed-dump"
    d.mkdir(parents=True, exist_ok=True)
    cases = [(f"{name}_n{n}", partial(fixed_dump_case, hx, name, n, d))
             for name in FIXED_DUMP_CASES for n in hx.within(FIXED_DUMP_TOKENS)]
    run_gate(hx, results, cases)
    return hx.finish(results, f"outputs in {d}")


def fixed_dump_case(hx: Harness, name: str, n: int, d: Path) -> ref.Report:
    kind, w, inputs = fixed_dump_layer(name, n, hx.rank, hx.device)
    state = hx.plan(kind, w)
    saved = {}
    try:
        for k, inp in enumerate(inputs):
            attn, res = hx.rows_of(inp, n)
            out = hx.buffers(n)
            hx.issue(hx.args_of(state, attn, res, out), attn, n, False)
            hx.bounded(f"fixed-dump {name} n{n} call {k}", n // 8)
            for key in OUTPUT_KEYS:
                saved[f"{key}@{k}"] = out[key].cpu()
    finally:
        hx.ext.close_moe(state)
    torch.save(saved, d / f"{name}_n{n}_r{hx.rank}.pt")
    return ref.Report()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--gate", required=True,
                    help=f"comma list of {', '.join(GATES)}; all (every one of them; copy-vs-root on a segment copy "
                         "only); use-count-control (alone)")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--detail", action="store_true",
                    help="also report the two-level quantization-point diagnostics (never a verdict)")
    ap.add_argument("--tokens", default="", help="accuracy: comma list of N (default: the quick or the full list)")
    ap.add_argument("--kernel-root", default="moe",
                    help="the MoE kernel's op root: moe (every request count) or a segment copy moe_b<min>_<max>")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    names = [g for g in args.gate.split(",") if g]
    if names == ["all"]:
        names = [g for g in GATES if g != "copy-vs-root" or args.kernel_root != "moe"]
    unknown = [g for g in names if g not in GATES and g != "use-count-control"]
    if not names or unknown or ("use-count-control" in names and len(names) > 1):
        ap.error(f"--gate: unknown {unknown}, empty, or use-count-control with other gates")
    if "copy-vs-root" in names and args.kernel_root == "moe":
        ap.error("--gate copy-vs-root compares a segment copy with the root: --kernel-root moe_b<min>_<max>")
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s")
    hx = Harness(args)
    if args.gate == "use-count-control":
        code = gate_use_count_control(hx)
        if code == 3:
            os._exit(code)
        hx.ext.moe_only_close(hx.ctx)
        dist.destroy_process_group()
        return code
    gates = names
    fns = {"accuracy": gate_accuracy, "replay-agreement": gate_replay_agreement, "poison": gate_poison,
           "n-evolution": gate_n_evolution, "late-rank0": gate_late_rank0, "rank-delay": gate_rank_delay,
           "copy-vs-root": gate_copy_vs_root, "fixed-dump": gate_fixed_dump}
    ok = True
    t0 = time.time()
    for g in gates:
        hx.gate = g
        tg = time.time()
        ok &= fns[g](hx)
        hx.log(f"gate {g} done in {time.time() - tg:.0f} s")
    hx.ext.moe_only_close(hx.ctx)
    if len(gates) > 1:
        hx.log(f"RESULT {','.join(gates)} {'PASS' if ok else 'FAIL'} ({math.ceil(time.time() - t0)} s)")
    dist.destroy_process_group()
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
