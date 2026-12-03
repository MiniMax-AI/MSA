"""Multi-request calls of the Attention kernels (1..32 requests per call) on four GPUs.

The suite runs one backend: the mega backend here (--backend mega, the default of this module)
or the non-mega backend (--backend non-mega, the default of
tests.inference.high_tps.msa_v1.attention.test_batch). Every call goes through the public API
(create_attention_tp_context(max_tokens=256), create_batch_attention_plan,
create_attention_runner(backend=...) -> prepare -> run). The
requests of a call share one random NVFP4 page pool through disjoint random page tables, with
mixed per-request KV lengths (short rows that see at most 16 pages, page-boundary lengths, 1M) and
q_len < 8; the indexer key path and layer_input are identical on the four ranks (the TP-replicated
production layout the context-parallel mode relies on). Each request of a call is checked against
independent references, as in test_mega_attention:

* Q / QI E4M3 codes within one E4M3 step of the FP64 projection; a token that fails only through
  input-rounding flips (an activation element whose BF16 / E4M3 rounding is ambiguous under any
  FP32 order of the input RMS statistic) passes when flipping some set of at most eight of its
  ambiguous codes makes every check of the token pass;
* the new K / V / KI cache rows (NVFP4 scale within one E4M3 step, values within one E2M1 step),
  and every other byte of the shared pool untouched;
* TopK: ascending, -1 padded, the local page last, and an exact top-15 of the history pages under
  the FP64 page scores of the kernel's own QI / KI bytes, up to the FP32 accumulation bound;
* attention (from the kernel's own Q and TopK) within 0.05 + 0.125 |reference| of the FP32
  reference; a (row, head) that misses it passes when it is within the bound of the reference with
  every probability within P_FLIP_MARGIN of an E4M3 rounding midpoint rounded down, or up;
* residual / post-attention norm within the propagated BF16 rounding bound of the rank-ordered
  TP4 sum.

Also: every request count 1..32 (every extension); a two-request call compared byte for byte
with its two one-request calls (reported; enforced with --strict-pair); bitwise run-to-run
determinism (same and fresh runner); calls of every extension interleaved on one TP4 context
(every call against the references, repeated calls bitwise equal; two layers of some request
counts sharing the context's arena of that count); one CUDA Graph of runners of different
request counts (some request counts in two layers) replayed with per-request KV-length changes
and in-place changed weights, inputs and caches; strided page tensors; the wait-deadline (wait_timeout_s)
build; contract rejections. The mega run creates its context with peer mappings, so the kernels for
1-2, 3-8, 9 and 13-16 requests score long requests context-parallel; calls with such requests are
checked against the references, compared bitwise with the same calls on a context without peer
mappings, and their use of the peer-exchange region is checked through its call counters. The
long variant of the mega backend (create_attention_runner(variant="long"): the modules whose every
kernel instance compiles the mode, here the 9-12 extension and the separate long build of the
17-32 extension) runs on the same context: its calls
against the references and bitwise equal to the default modules' calls (long requests scored
context-parallel on the long modules, head-sharded on the default ones), interleaved and in one
CUDA Graph with the default modules (one replay with a request of 2047 history pages, head-sharded
on every layer, then one with a request of 2048 history pages, which the long builds and the 13-16
kernels score context-parallel under replay), its workspace layout, and the context-parallel rule
every mega module binds (cp4_rule, mega_attention.long_rule). With --cross-kind (the default of the non-mega run): calls of the
non-mega and the mega modules of every range interleaved on one TP4 context (every call against
the references, repeated calls bitwise equal) and one CUDA Graph mixing both kinds.

Usage (--quick: a third of the matrix):

    ALLOW_JIT=1 torchrun --standalone --nproc-per-node=4 \\
        -m tests.inference.high_tps.msa_v1.mega_attention.test_batch
    ALLOW_JIT=1 torchrun --standalone --nproc-per-node=4 \\
        -m tests.inference.high_tps.msa_v1.attention.test_batch
"""

import argparse
import dataclasses
import itertools
import math
import os
from types import SimpleNamespace

import torch
import torch.distributed as dist

from inference.high_tps.msa_v1 import mega_attention
from inference.high_tps.msa_v1.attention import (
    AttentionCache,
    AttentionConfig,
    create_attention_runner,
    create_attention_tp_context,
    create_batch_attention_plan,
)

from tests.inference.high_tps.msa_v1.attention.test_backends import (
    reconstruct_mxfp8,
    reference_attention,
)
from tests.inference.high_tps.msa_v1.mega_attention import fixtures as fx
from tests.inference.high_tps.msa_v1.mega_attention import oracle
from tests.inference.high_tps.msa_v1.mega_attention.test_mega_attention import (
    Q_SLACK,
    WORLD,
    Results,
    gather_all,
    outputs,
    poison,
    run_once,
)

HIDDEN = 6144
LENGTHS = (8, 9, 129, 2048, 2049, 2050, 2057, 8192, 32769, 131073, 524289, 1048576, 2048, 129)
Q_CYCLE = (8, 1, 8, 5, 8, 3, 8, 7, 6, 8, 2, 4)
# (q_len, per-request kv) of extra matrix cases: all-short, all-long and page-boundary batches,
# one long request among short ones and the reverse, at the edges of every extension's range.
EXTRA_CASES = (
    (8, (8,) * 32), (1, (8,) * 25), (8, (1048576,) * 8), (8, (1048576,) * 16),
    (8, (1048576,) * 32), (5, (2049,) * 17), (8, (131073,) * 23), (8, (131073,) * 24), (8, (1048576,) + (2048,) * 31),
    (8, (1048576,) * 12 + (8,)), (3, (9,) * 16 + (2049,) * 16), (8, (262144,) * 31 + (2176,)),
    # 17 requests, one with 23 history pages: fewer than the six CTAs without a row or finisher task
    # score before the row CTAs start, so only those CTAs take pages.
    (8, (8,) * 8 + (2945,) + (8,) * 8),
)
DETERMINISM = ((8, (129, 2049)), (8, (2049, 32769, 8, 8192, 131073, 9, 2057)),
               (6, (1048576, 2048) * 6), (8, (8192, 9, 2049, 131073) * 4),
               (8, (32769, 129, 8, 2049, 524289) * 4), (8, (1048576,) * 32),
               # B13 / B14 short contexts: the PROJ CTAs without a row (the CTAs from B * 8 to 119).
               (8, (8,) * 13), (8, (2048,) * 13), (8, (129,) * 14), (8, (8,) * 14),
               # 17 and 20 requests: the rows past one 128-token tile, without and with overflow rows.
               (8, (2049, 32769, 8, 8192, 131073, 9, 2057, 129) * 2 + (1048576,)),
               (6, (32769, 129, 8, 2049, 524289) * 4))
# Request counts of the interleaved calls: every extension, regions shared and not shared;
# (requests, 1) is a second layer (own weights and caches) of that count, which shares the
# context's arena of the count with layer 0.
ALTERNATION = (1, (1, 1), 2, 5, 12, (12, 1), 14, 18, 30, 3, 1, 9, 16, 24, 25, 2, (2, 1), 32, 8,
               13, 17, 1, 30, (30, 1), 12, (1, 1), (12, 1), (2, 1), (30, 1))
# (requests, q_len) per layer; layers 1 / 3, 6 / 8 and 7 / 9 share an arena (also in the
# cross-kind graph, where even layers are non-mega and odd layers mega).
GRAPH_LAYERS = ((3, 8), (12, 7), (16, 4), (12, 8), (24, 8), (32, 6), (2, 8), (1, 8), (2, 5), (1, 8), (23, 8))
# The --backend names of the suite and the create_attention_runner backend they select.
BACKENDS = {"non-mega": None, "mega": "mega"}
# The long variant of the mega backend (create_attention_runner(backend="mega", variant="long"):
# the modules whose every kernel instance compiles the context-parallel indexer mode,
# mega_attention._build.LONG_FAMILY), a kind of this suite's calls beside the --backend names.
LONG = "mega-long"
# (kind, requests[, layer]) of the default modules and the long variant interleaved on one
# context: both variants of every request count of the 9-12 extension (separate modules and
# arenas, the 128-token mailbox shared with 13-16 requests), long requests among them; then both
# variants of every request count of the 17-32 extension (the long variant: a separate build
# sharing the 256-token mailbox and its generation words with the default module).
VARIANT_ALTERNATION = (("mega", 10), (LONG, 10), ("mega", 14), (LONG, 12), ("mega", 12), (LONG, 11),
                       ("mega", 9), (LONG, 9), ("mega", 16), (LONG, 10, 1), ("mega", 10, 1), (LONG, 12),
                       ("mega", 11), (LONG, 10), ("mega", 13), (LONG, 11, 1), ("mega", 11, 1), (LONG, 9),
                       ("mega", 10), (LONG, 12, 1), ("mega", 12, 1), (LONG, 10),
                       ("mega", 17), (LONG, 17), ("mega", 24), (LONG, 24), (LONG, 19), ("mega", 19),
                       ("mega", 32), (LONG, 32), (LONG, 25), ("mega", 25), ("mega", 21, 1), (LONG, 21, 1),
                       (LONG, 28), ("mega", 28), ("mega", 18), (LONG, 23), (LONG, 17), ("mega", 23),
                       (LONG, 30, 1), ("mega", 30, 1), ("mega", 20), (LONG, 20), (LONG, 32), ("mega", 27),
                       (LONG, 27), ("mega", 22), (LONG, 22), (LONG, 26), ("mega", 26), ("mega", 29),
                       (LONG, 29), (LONG, 31), ("mega", 31), (LONG, 18), ("mega", 24))
# The kind of every GRAPH_LAYERS layer of the graph mixing both variants (the two 12-request
# layers one of each variant, the 23-, 24- and 32-request layers the long build of the 17-32
# extension; the long variant of the other request counts is the default module).
VARIANT_GRAPH = ("mega", LONG, LONG, "mega", LONG, LONG, "mega", LONG, LONG, "mega", LONG)
# Calls with requests long enough for the mega kernels' context-parallel indexer mode (the
# kernels for 1-2, 3-8, 9 and 13-16 requests; the threshold is 4608 history pages for one
# request, 12288 pages over both requests of a two-request call, 2048 pages per request at 3-9 and
# 13-16 requests; the default kernels for 10-12 and 17-32 requests have no such mode, the long
# variant's have it at 2048 for 10-12 requests and at the build's MEGA_ATTENTION_CP4_MIN_PAGES
# (2048) for 17-32), beside short requests: run on a context with peer mappings (the mode on) and
# on one without (off).
CONTEXT_PARALLEL = (
    (8, (1048576,)), (3, (589825,)), (8, (1048576, 1048576)), (8, (786433, 786433)),
    (8, (1048576, 2049, 32769)), (6, (4096, 524289, 8192, 1048576, 2049, 8, 4096, 32769)),
    (8, (4096,) * 7 + (393216,)), (8, (262145,) * 4), (8, (327680,) * 4),
    (8, (1048576,) + (4096,) * 8),
    (8, (1048576,) + (4096,) * 12), (7, (4096, 8, 524289, 4096, 1048576, 4096, 4096, 2049, 4096,
                                         4096, 4096, 4096, 4096, 393216, 4096, 4096)),
    # 13-16 requests: the long side of the threshold (exactly 2048 pages at 15, 2049 at 13), and two
    # requests of 5881 pages among requests of 20 pages at 13 (on rank 0 the context-parallel items
    # take every CTA, so the head-sharded class of the work split is empty).
    (8, (4096,) * 14 + (262145,)), (5, (262273, 4096) * 6 + (262273,)),
    (8, (2688,) * 5 + (752769, 752896) + (2561,) * 6),
    # 17-32 requests (the long variant's mode): a long request among short ones, two long
    # requests, the long side of the threshold (exactly 2048 pages at 17, 18, 20 and 24; 2111 at
    # 21, 24 and 25), requests of 2048..3647 pages at 17 and 18 (one on the rows of the second
    # 128-token tile), a long request on overflow rows (20: rows 152..159), a long request scored
    # on the CTAs without a row (17: the finishers 136..141 in request blocks; 18: CTAs 144..147)
    # and all-long calls.
    (8, (4096,) * 8 + (1048576,) + (4096,) * 8),
    (8, (4096,) * 5 + (466944,) + (4096,) * 11),
    (8, (4096,) * 5 + (458752,) + (4096,) * 11),
    (8, (4096,) * 9 + (262145,) + (4096,) * 7),
    (8, (4096,) * 16 + (393216,)),
    (8, (2049,) * 16 + (1048576,)),
    (6, (4096, 4096, 393216) + (4096,) * 15),
    (8, (262145,) + (4096,) * 17),
    (8, (4096,) * 17 + (393216,)),
    (8, (4096,) * 18 + (393216,)),
    (8, (4096,) * 19 + (262145,)),
    (8, (4096, 4096, 524288) + (4096,) * 14 + (524288, 4096, 4096)),
    (7, (4096,) * 10 + (270336,) + (4096,) * 10),
    (7, (1048576,) + (4096,) * 20 + (524289,)),
    (8, (524289,) * 23),
    (6, (4096,) * 3 + (1048576,) + (4096,) * 20),
    (8, (4096, 4096, 524288) + (4096,) * 9 + (524288,) + (4096,) * 11),
    (8, (1048576,) * 24),
    (8, (4096,) * 12 + (270336,) + (4096,) * 11),
    (8, (4096,) * 7 + (262145,) + (4096,) * 16),
    (8, (4096,) * 12 + (1048576,) + (4096,) * 12),
    (8, (4096,) * 12 + (270336,) + (4096,) * 12),
    (8, (4096, 4096, 524288) + (4096,) * 22 + (524288, 4096, 4096)),
    (8, (4096,) * 26 + (393216,)),
    (5, (4096,) * 3 + (1048576,) + (4096,) * 28),
    (8, (524289,) * 26),
) + tuple(
    # A query chunk straddles a page boundary while request-wide CP quarters are
    # uneven. Every row must retain the request's partition and clip its causal tail.
    (8, (262272 + remainder,) + (4096,) * (batch - 1))
    for batch in range(3, 9)
    for remainder in (1, 7)
) + tuple(
    (8, (length,) * batch)
    for batch in (4, 8)
    for length in (262401, 262535)
)
# Requests below the mode's threshold on a context with peer mappings (at 13-16 requests the short
# side of the threshold, 2047 pages, beside short requests and fifteen times beside 2046 pages), and
# long requests of the request counts whose default kernels have no mode (10-12): every request
# head-sharded on the default modules; the long variant scores the long requests of 10-12
# context-parallel. Then calls of 17-32 requests below the long variant's rule (the short side of
# the threshold, 2047 pages, at 17, 18, 21, 24 and 25), 32-request calls with a request of exactly
# 128 pages and one whose new rows straddle pages 127 / 128 (page-boundary lengths far below the
# rule) and all-short calls: head-sharded on both variants.
CONTEXT_PARALLEL_SHORT = ((8, (589824,)), (3, (262145,)), (8, (2049, 327680)), (8, (655361, 8)), (8, (786432, 786433)), (8, (262144,) * 4),
                          (8, (1048576,) + (4096,) * 9), (8, (4096,) * 10 + (1048576,)),
                          (8, (4096,) * 11 + (1048576,)),
                          (8, (524289, 4096, 4096, 4096, 4096, 4096, 4096, 524289, 4096, 4096, 4096, 4096)),
                          (8, (1048576,) * 10), (6, (1048576,) * 11), (8, (1048576,) * 12),
                          (8, (262145,) * 11 + (262144,)),
                          (8, (4096,) * 13),
                          (7, (4096,) * 5 + (262017,) + (4096,) * 8), (8, (262017,) * 15 + (262016,)),
                          (8, (4096,) * 5 + (262144,) + (4096,) * 11),
                          (8, (4096,) * 16 + (262144,)),
                          (6, (4096, 4096, 262144) + (4096,) * 15),
                          (8, (4096,) * 10 + (262144,) + (4096,) * 10),
                          (8, (4096,) * 3 + (262144,) + (4096,) * 20),
                          (8, (4096,) * 24),
                          (8, (4096,) * 12 + (262144,) + (4096,) * 12),
                          (8, (4096,) * 12 + (32768,) + (4096,) * 12),
                          (8, (4096,) * 3 + (16384,) + (4096,) * 28),
                          (8, (4096,) * 3 + (16385,) + (4096,) * 28),
                          (8, (4096,) * 32),
                          (8, (4096,) * 17))
# (backend, requests[, layer]) of the interleaved calls of both kinds on one context: every range
# of either kind follows a call of the other kind on the same and on other mailbox regions.
CROSS_KIND = ((None, 1), (None, 1, 1), ("mega", 1), (None, 2), ("mega", 2), ("mega", 2, 1),
              ("mega", 5), (None, 7), (None, 12), ("mega", 9), ("mega", 16), (None, 13),
              (None, 18), ("mega", 24), ("mega", 30), (None, 25), (None, 32), ("mega", 32),
              ("mega", 3), (None, 1), ("mega", 12), (None, 16), ("mega", 20), (None, 2),
              ("mega", 1), (None, 30), ("mega", 8), (None, 1, 1), ("mega", 2, 1))
# cp4_rule(B) of the default modules: (the history pages from which a request, or a call when False, is scored
# context-parallel; 0 for the default instances without the mode, whose long variant is a separate build).
DEFAULT_RULES = {1: (4608, True), 2: (12288, False), **{b: (2048, True) for b in (*range(3, 10), *range(13, 17))},
                 **{b: (0, True) for b in (10, 11, 12, *range(17, 33))}}
GRAPH_STEPS = ((8192, 2049, 129, 131073, 8, 32769, 2057, 9) * 4,
               (32769, 8, 131073, 129, 2049, 8192, 9, 2057) * 4,
               (8,) * 32,
               (2049,) * 32)
# The variant graph's steps: GRAPH_STEPS, then a step whose request 11 (a request of the 12-, 16-, 23-, 24- and
# 32-request layers) has 2047 history pages, which every one of these layers scores head-sharded, then one where it
# has 2048 history pages, which the 16-request layer's default module and the long builds of the 12-, 23-, 24- and
# 32-request layers score context-parallel under replay (the default module of the other 12-request layer has no
# mode: head-sharded).
VARIANT_GRAPH_STEPS = GRAPH_STEPS + ((2049,) * 11 + (262032,) + (8192, 129, 32769, 8) * 5,
                                     (2049,) * 11 + (262160,) + (8192, 129, 32769, 8) * 5)
FLIP_MARGIN = 2.0 ** -16  # relative distance of any FP32-order input statistic from FP64 (~1e-6)
MAX_FLIPS = 8  # most input flips one certificate combines
MAX_FLIP_SUBSETS = 4096  # flip subsets tried per token, smallest first
# A probability this close (relative) to an E4M3 rounding midpoint may round either way in the
# kernel: the relative error scale of its FP32 ex2.approx exponential (a few FP32 ulp; the FP32
# rounding of its exponent bias m c - log2 448 and of its score sums is of the same order).
P_FLIP_MARGIN = 2.0 ** -21


def matrix_cases():
    """Every request count 1..32 with mixed lengths, then the extra cases."""
    cases = []
    for batch in range(1, 33):
        start = (5 * batch) % len(LENGTHS)
        kv_lens = tuple(LENGTHS[(start + 3 * b) % len(LENGTHS)] for b in range(batch))
        cases.append((Q_CYCLE[batch % len(Q_CYCLE)], kv_lens))
    return cases + list(EXTRA_CASES)


class BatchCase:
    """Rank-local operands of one B-request call (shared page pool) and per-request views."""

    def __init__(self, device, seed, q_len, kv_lens, page_pad=0, rope_rows=None, backend="mega"):
        self.device, self.q_len, self.kv_lens = device, q_len, list(kv_lens)
        self.batch, self.backend = len(self.kv_lens), backend
        self.generator = torch.Generator(device=device).manual_seed(seed)
        self.weights = fx.make_weights(device, self.generator)
        self.cache = fx.make_batch_cache(device, self.generator, self.kv_lens, page_pad)
        self.layer_input = self.random_input()
        fx.replicate_indexer_key_path(self.weights, self.cache, self.layer_input, self.kv_lens,
                                      fx.shared_seed(q_len, self.kv_lens, page_pad))
        self.positions = torch.cat([torch.arange(kv - 8, kv, dtype=torch.int64, device=device)
                                    for kv in self.kv_lens])
        self.slot_mapping = fx.batch_slot_mapping(self.cache, self.kv_lens, q_len, device)
        self.cos_sin = fx.rope_cache(device, rope_rows or max(self.kv_lens))
        self.plan_info = fx.make_batch_plan_info(self.kv_lens, device)
        self.pristine = fx.snapshot_cache(self.cache)

    def random_input(self):
        values = torch.randn((8 * self.batch, HIDDEN), generator=self.generator,
                             device=self.device) * 0.75
        return values.to(torch.bfloat16)

    def prepare(self, context, buffers, config=None, kind=None):
        """A runner of this case's kind (or `kind`) on `context` and its plan of the case."""
        runner = create_attention_runner(weights=self.weights, tp_context=context,
                                         config=config or AttentionConfig(),
                                         **runner_kwargs(self.backend if kind is None else kind))
        plan = runner.prepare(
            q_len=self.q_len, layer_input=self.layer_input, positions=self.positions,
            slot_mapping=self.slot_mapping, cos_sin_cache=self.cos_sin, cache=self.cache,
            buffers=buffers, plan_info=self.plan_info,
        )
        return runner, plan

    def set_kv(self, kv_lens):
        self.kv_lens = list(kv_lens)
        self.plan_info.kv_segment_lens.copy_(torch.tensor(self.kv_lens, dtype=torch.int32))
        self.positions.copy_(torch.cat([torch.arange(kv - 8, kv, device=self.device)
                                        for kv in self.kv_lens]))
        self.slot_mapping.copy_(fx.batch_slot_mapping(self.cache, self.kv_lens, self.q_len,
                                                      self.device))

    def request(self, b):
        """Request b's operands: rows 8 b .. 8 b + 7 and page-table row b of the shared pool."""
        rows = slice(8 * b, 8 * b + 8)
        cache = AttentionCache(**{name: getattr(self.cache, name) for name in fx.CACHE_FIELDS},
                               kv_indices=self.cache.kv_indices[b:b + 1],
                               indexer_page_table=self.cache.indexer_page_table[b])
        return SimpleNamespace(
            weights=self.weights, cache=cache, q_len=self.q_len, kv_len=self.kv_lens[b],
            layer_input=self.layer_input[rows], positions=self.positions[rows],
            slot_mapping=self.slot_mapping[rows], cos_sin=self.cos_sin, row_offset=8 * b,
        )


def request_buffers(buffers, b):
    rows = slice(8 * b, 8 * b + 8)
    names = ("q", "qi", "kv_block_indexes", "output", "attention_residual", "post_attention_norm")
    return {name: getattr(buffers, name)[rows] for name in names}


def input_flip_alternatives(layer_input, gamma, eps):
    """(reference dequantized activation, per token [(k, alternative value)] or None when a UE8M0
    group scale itself is ambiguous)."""
    base = oracle.quantize_input(layer_input, gamma, eps)
    x, g = layer_input.double(), gamma.double()
    v = x * (1.0 / torch.sqrt((x * x).sum(-1, keepdim=True) / HIDDEN + eps)) * (1.0 + g)
    ends = [(v * (1.0 + sign * FLIP_MARGIN)).to(torch.bfloat16).float() for sign in (-1.0, 1.0)]
    groups = [end.view(8, HIDDEN // 32, 32) for end in ends]
    codes = [oracle.ue8m0_round_up(group.abs().amax(-1) / 448.0) for group in groups]
    normalized = oracle.normalized_input(layer_input, gamma, eps).float()
    base_code = oracle.ue8m0_round_up(normalized.view(8, HIDDEN // 32, 32).abs().amax(-1) / 448.0)
    ambiguous_scale = (codes[0] != base_code) | (codes[1] != base_code)
    inverse = torch.where(base_code > 0, torch.exp2(127.0 - base_code.float()), 0.0)[..., None]
    scale = oracle.pow2(base_code).repeat_interleave(32, -1)
    candidates = [(group * inverse).to(torch.float8_e4m3fn).double().view(8, HIDDEN) * scale
                  for group in groups]
    alternatives = []
    for token in range(8):
        if bool(ambiguous_scale[token].any()):
            alternatives.append(None)
            continue
        found = []
        for candidate in candidates:
            for k in (candidate[token] != base[token]).nonzero().flatten().tolist():
                value = candidate[token, k].item()
                if (k, value) not in found:
                    found.append((k, value))
        alternatives.append(found)
    return base, alternatives


def projection_failures(request, view, config, dense, heads, tokens=range(8)):
    """{token: [(check, message)]} of the Q / QI codes and the token's new K / V / KI cache row."""
    q = view["q"].view(torch.uint8).view(torch.float8_e4m3fn).double()
    qi = view["qi"].view(torch.uint8).view(torch.float8_e4m3fn).double()
    scales = {"k": config.k_dequant_scale, "v": config.v_dequant_scale,
              "ki": config.ki_dequant_scale}
    failing = {}
    for token in tokens:
        messages = []
        for name, got, reference in (("q", q[token], heads[token, :16]),
                                     ("qi", qi[token], heads[token, 18])):
            error = (got - reference.clamp(-448, 448)).abs()
            bad = ~(error <= oracle.e4m3_spacing(reference) * 1.0001 + Q_SLACK)  # NaN fails
            if torch.any(bad):
                messages.append((name, f"token {token}: {int(bad.sum())} codes off by more than "
                                       f"one E4M3 step (max error {error.max().item():.4g})"))
        slot = int(request.slot_mapping[token])
        if slot >= 0:
            for name, head, scale_name in (("k", 16, "k_scale"), ("v", 17, "v_scale"),
                                           ("ki", 19, "ki_scale")):
                data = dense[name].reshape(-1, 64)[slot:slot + 1]
                scale = dense[scale_name].view(torch.uint8).reshape(-1, 8)[slot:slot + 1]
                try:
                    oracle.assert_nvfp4_close(name, data, scale, heads[token:token + 1, head],
                                              scales[name])
                except AssertionError as error:
                    messages.append((name, f"token {token}: {error}"))
        if messages:
            failing[token] = messages
    return failing


def certify_flips(request, view, config, dense, inputs, failing):
    """(tokens still failing {token: [(check, message)]}, certified input flips)."""
    base, alternatives = input_flip_alternatives(request.layer_input, request.weights.input_norm,
                                                 config.input_norm_eps)
    remaining, flips = {}, 0
    for token, messages in failing.items():
        options, certified = alternatives[token] or [], False
        subsets = itertools.chain.from_iterable(
            itertools.combinations(range(len(options)), count)
            for count in range(1, min(MAX_FLIPS, len(options)) + 1))
        for subset in itertools.islice(subsets, MAX_FLIP_SUBSETS):
            activation = base.clone()
            for i in subset:
                k, value = options[i]
                activation[token, k] = value
            heads = oracle.reference_projection(inputs, request.weights, config.input_norm_eps,
                                                config.head_norm_eps, activation)
            if not projection_failures(request, view, config, dense, heads, tokens=(token,)):
                certified, flips = True, flips + len(subset)
                break
        if not certified:
            note = ("a UE8M0 input scale is ambiguous" if alternatives[token] is None
                    else f"{len(options)} ambiguous input codes")
            remaining[token] = messages + [(messages[0][0], f"token {token}: no input-rounding "
                                                            f"flip certificate ({note})")]
    return remaining, flips


def check_request(request, view, output_scale, config, dense, failures, report, tag):
    """Every output of one request of a call against its references; returns (err2, ref2)."""

    def check(name, function):
        try:
            function()
        except AssertionError as error:
            failures.append(f"{tag}{name}: {error}")

    inputs = dict(layer_input=request.layer_input, positions=request.positions,
                  cos_sin_cache=request.cos_sin)
    heads = oracle.reference_projection(inputs, request.weights, config.input_norm_eps,
                                        config.head_norm_eps)
    failing = projection_failures(request, view, config, dense, heads)
    if failing:
        failing, flips = certify_flips(request, view, config, dense, inputs, failing)
        report["input_flips"] = report.get("input_flips", 0) + flips
    for _, messages in sorted(failing.items()):
        failures.extend(f"{tag}{name}: {message}" for name, message in messages)

    kv_len, cache = request.kv_len, request.cache
    ids = view["kv_block_indexes"].reshape(8, 16).cpu()

    def topk_exact():
        scores = oracle.reference_page_scores(
            view["qi"].view(torch.uint8), dense["ki"], dense["ki_scale"].view(torch.uint8),
            cache.indexer_page_table, kv_len,
        ).cpu()
        qi = view["qi"].view(torch.float8_e4m3fn).double().abs().cpu()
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
            # FP32 accumulation of 128 exact E4M3 x E4M3 products: |error| <= 128 * 2^-24 sum |q k|
            tolerance = 8e-6 * float(qi[row].sum()) * ki_max + 1e-12
            if unselected.any():
                best_out = float(history[unselected].max())
                worst_in = float(history[chosen].min())
                assert worst_in >= best_out - tolerance, (
                    f"row {row}: a selected page scores {worst_in:.6g} below an unselected page "
                    f"{best_out:.6g} (tolerance {tolerance:.3g})"
                )

    check("topk", topk_exact)

    def attention_reference(probability_bias=1.0):
        return reference_attention(
            view["q"], cache, view["kv_block_indexes"], kv_len, splits=16,
            logit_scale=config.sm_scale * config.k_dequant_scale, v_scale=config.v_dequant_scale,
            probability_bias=probability_bias,
        )

    reference = attention_reference()
    value = reconstruct_mxfp8(view["output"], output_scale, request.row_offset)
    delta = (value.float() - reference).abs()
    valid = slice(8 - request.q_len, 8)

    def attention_close():
        assert torch.isfinite(value[valid]).all(), "attention output has non-finite values"
        excess = delta - (0.05 + 0.125 * reference.abs())
        inside = (excess <= 0).all(-1)  # [row, head]
        if torch.all(inside[valid]):
            return
        certified = inside.clone()
        for bias in (1.0 - P_FLIP_MARGIN, 1.0 + P_FLIP_MARGIN):
            alternative = attention_reference(bias)
            certified |= ((value.float() - alternative).abs()
                          <= 0.05 + 0.125 * alternative.abs()).all(-1)
        missing = ~certified[valid]  # [valid row, head]
        cells = (missing.nonzero().cpu() + torch.tensor([8 - request.q_len, 0])).tolist()
        assert not cells, (
            f"attention (row, head) {cells[:4]} beyond the bound by up to "
            f"{excess[valid][missing].max().item():.4g} without a probability-rounding certificate")
        report["probability_flips"] = report.get("probability_flips", 0) + int(
            (~inside[valid]).sum())

    check("attention", attention_close)
    squares = (delta[valid].double().pow(2).sum().item(),
               reference[valid].double().pow(2).sum().item())

    residual_ref, norm_ref, residual_bound, norm_bound = oracle.reference_tail(
        value, request.weights, request.layer_input, config.post_attention_norm_eps, gather_all)
    for name, got, want, limit in (
        ("residual", view["attention_residual"], residual_ref, residual_bound),
        ("norm", view["post_attention_norm"], norm_ref, norm_bound),
    ):
        got, want, limit = got[valid].float(), want[valid].float(), limit[valid]
        ratio = ((got - want).abs() / limit).max().item()
        report[f"{name}_ratio"] = max(report.get(f"{name}_ratio", 0.0), round(ratio, 3))

        def tail_close(name=name, got=got, ratio=ratio):
            assert torch.isfinite(got).all(), f"{name} has non-finite values"
            assert ratio <= 1.0, f"error {ratio:.2f}x the propagated rounding bound"

        check(name, tail_close)
    return squares


def check_call(case, buffers, config, failures, report, tag=""):
    """Every request of one call against its references (collective: every rank checks the same
    requests in the same order) and the shared pool outside the call's new rows untouched."""
    dense = {name: getattr(case.cache, name).contiguous() for name in fx.CACHE_FIELDS}
    rows = case.slot_mapping[case.slot_mapping >= 0]
    pages, slots = rows // 128, rows % 128
    for field in fx.CACHE_FIELDS:
        storage = fx.backing(getattr(case.cache, field))
        view = getattr(case.cache, field).view(torch.uint8)
        expected = case.pristine[field].clone()
        expected.as_strided(view.shape, view.stride(), view.data_ptr() - storage.data_ptr())[
            pages, 0, slots] = view[pages, 0, slots]
        if not torch.equal(expected, storage):
            failures.append(f"{tag}{field}: bytes outside the slot_mapping rows changed")
        del expected
    err2 = ref2 = 0.0
    for b in range(case.batch):
        e, r = check_request(case.request(b), request_buffers(buffers, b), buffers.output_scale,
                             config, dense, failures, report, f"{tag}request {b} (kv {case.kv_lens[b]}) ")
        err2, ref2 = err2 + e, ref2 + r
    report["attention_rel_l2"] = round(math.sqrt(err2 / max(ref2, 1e-30)), 5)
    return err2, ref2


def run_matrix(results, device, rank, context, config, cases, backend="mega"):
    """Every case of the matrix against the references."""
    for index, (q_len, kv_lens) in enumerate(cases):
        case = BatchCase(device, 6007 * index + 911 * q_len + rank * 100003, q_len, kv_lens,
                         backend=backend)
        buffers = fx.make_buffers(device, case.batch)
        poison(buffers)
        runner, plan = case.prepare(context, buffers)
        run_once(plan)
        failures, report = [], {}
        check_call(case, buffers, config, failures, report)
        results.record(f"matrix B={case.batch} q={q_len} kv={_short(kv_lens)} {report}", failures)
        del plan, runner, buffers, case
        torch.cuda.empty_cache()


def run_pair_equivalence(results, device, rank, context, strict, backend="mega"):
    """A two-request call against its two one-request calls, byte for byte. The two-request
    instance has its own device code, so equality is reported (and enforced with --strict-pair)
    rather than required."""
    for index, (q_len, kv_lens) in enumerate(((8, (2049, 131073)), (3, (1048576, 2048)),
                                              (8, (8, 129)), (5, (32769, 1048576)))):
        case = BatchCase(device, 7717 * index + 3 + rank * 100003, q_len, kv_lens, backend=backend)
        buffers = fx.make_buffers(device, 2)
        runner, plan = case.prepare(context, buffers)
        run_once(plan)
        after = fx.snapshot_cache(case.cache)
        failures = []
        for b in range(2):
            fx.restore_cache(case.cache, case.pristine)
            request = case.request(b)
            single = fx.make_buffers(device, 1)
            one = runner.prepare(
                q_len=q_len, layer_input=request.layer_input.contiguous(),
                positions=request.positions.contiguous(),
                slot_mapping=request.slot_mapping.contiguous(), cos_sin_cache=case.cos_sin,
                cache=AttentionCache(**{name: getattr(case.cache, name) for name in fx.CACHE_FIELDS},
                                     kv_indices=case.cache.kv_indices[b:b + 1].clone(),
                                     indexer_page_table=case.cache.indexer_page_table[b].clone()),
                buffers=single, plan_info=fx.make_plan_info(kv_lens[b], device),
            )
            run_once(one)
            rows, valid = slice(8 * b, 8 * b + 8), slice(8 - q_len, 8)
            for name in ("q", "qi", "kv_block_indexes", "output", "attention_residual",
                         "post_attention_norm"):
                got = getattr(buffers, name)[rows][valid].view(torch.uint8)
                want = getattr(single, name)[valid].view(torch.uint8)
                if not torch.equal(got, want):
                    failures.append(f"request {b} {name}: {int((got != want).sum())} bytes differ")
            got = reconstruct_mxfp8(buffers.output[rows], buffers.output_scale, 8 * b)[valid]
            want = reconstruct_mxfp8(single.output, single.output_scale)[valid]
            if not torch.equal(got, want):
                failures.append(f"request {b} output scales differ")
            for name in fx.CACHE_FIELDS:
                slots = request.slot_mapping[request.slot_mapping >= 0]
                width = 8 if name.endswith("scale") else 64
                mine = fx.backing(getattr(case.cache, name)).view(-1, width)[slots]
                theirs = after[name].view(-1, width)[slots]
                if not torch.equal(mine, theirs):
                    failures.append(f"request {b} cache {name}: the rows differ")
            del one, single
        label = f"two-request call vs two one-request calls q={q_len} kv={list(kv_lens)}"
        if not strict:
            label += f" (report only: {'; '.join(failures) if failures else 'byte-identical'})"
            failures = []
        results.record(label, failures)
        del plan, runner, case


def run_determinism(results, device, rank, context, cases, backend="mega"):
    """Bitwise identical outputs over repeated calls on one runner and on a fresh runner."""
    for index, (q_len, kv_lens) in enumerate(cases):
        case = BatchCase(device, 3313 * index + 41 + rank * 100003, q_len, kv_lens, backend=backend)
        buffers = fx.make_buffers(device, case.batch)
        runner, plan = case.prepare(context, buffers)
        first, failures = None, []
        for call in range(5):
            if call == 4:
                del plan, runner
                runner, plan = case.prepare(context, buffers)
            fx.restore_cache(case.cache, case.pristine)
            poison(buffers)
            run_once(plan)
            got = outputs(buffers, case.cache)
            if first is None:
                first = got
                continue
            differing = [name for name in got if not torch.equal(got[name], first[name])]
            if differing:
                kind = "fresh runner" if call == 4 else "same runner"
                failures.append(f"call {call} ({kind}) differs from call 0 in {differing}")
        results.record(f"determinism B={case.batch} q={q_len} kv={_short(kv_lens)}", failures)
        del plan, runner, case, first


def run_alternation(results, device, rank, context, config, backend="mega", calls=None):
    """Calls of every extension interleaved on one TP4 context (shared multi-token mailbox
    regions, generation words and arenas): every call against the references, and every repeated
    (backend, request count, layer) bitwise equal to its first call. calls: (backend, requests[,
    layer]) tuples, by default ALTERNATION on `backend`; layer 1 is a second layer of that
    request count (own weights and caches) sharing the context's arena with layer 0."""
    if calls is None:
        calls = tuple((backend, *entry) if isinstance(entry, tuple) else (backend, entry)
                      for entry in ALTERNATION)
    calls = tuple(call if len(call) == 3 else (*call, 0) for call in calls)
    mixed = len({kind for kind, _, _ in calls}) > 1
    cases, first = {}, {}
    for kind, batch, layer in sorted(set(calls), key=lambda call: (str(call[0]), *call[1:])):
        kv_lens = tuple(LENGTHS[(2 * batch + 5 * b + 3 * layer) % len(LENGTHS)]
                        for b in range(batch))
        cases[kind, batch, layer] = BatchCase(device, 8111 * batch + 977 * layer + rank * 100003,
                                              8, kv_lens, backend=kind)
    for step, call in enumerate(calls):
        kind, batch, layer = call
        label = (f"call {step} B={batch}" + (f" layer {layer}" if layer else "")
                 + (f" {_kind(kind)}" if mixed else ""))
        case, failures, report = cases[call], [], {}
        fx.restore_cache(case.cache, case.pristine)
        buffers = fx.make_buffers(device, batch)
        poison(buffers)
        runner, plan = case.prepare(context, buffers)
        run_once(plan)
        check_call(case, buffers, config, failures, report, tag=f"{label} ")
        got = outputs(buffers, case.cache)
        if call in first:
            changed = [name for name in got if not torch.equal(got[name], first[call][name])]
            if changed:
                failures.append(f"{label} differs from its first call in {changed}")
        else:
            first[call] = got
        results.record(f"alternation {label}", failures)
        del plan, runner, buffers
    for batch in sorted({batch for _, batch, _ in first}):
        if mixed and (None, batch, 0) in first and ("mega", batch, 0) in first:
            # The two kinds run their own device code: equality is reported, not required.
            mine, theirs = first[None, batch, 0], first["mega", batch, 0]
            differing = [name for name in mine if not torch.equal(mine[name], theirs[name])]
            results.record(f"non-mega vs mega B={batch} on the same inputs (report only: "
                           f"{'differ in ' + str(differing) if differing else 'byte-identical'})", [])
    for kind, batch, layer in sorted(first, key=lambda call: (str(call[0]), *call[1:])):
        if kind == LONG and ("mega", batch, layer) in first:
            # Both variants of one call: the same results through the mode or the head-sharded path.
            mine, theirs = first["mega", batch, layer], first[kind, batch, layer]
            differing = [name for name in mine if not torch.equal(mine[name], theirs[name])]
            results.record(f"mega vs its long variant B={batch}" + (f" layer {layer}" if layer else ""),
                           [f"differ in {differing}"] if differing else [])
    del cases, first
    torch.cuda.empty_cache()


def run_graph(results, device, rank, context, config, backend="mega", backends=None, name="graph",
              steps=GRAPH_STEPS):
    """One CUDA Graph of runners with different request counts on one context, replayed with
    per-request KV-length changes (`steps`: every replay's KV length per request) and in-place
    changed weights, inputs and caches. backends: one backend per GRAPH_LAYERS entry (default:
    `backend` for every layer). Request b's page pool holds its longest length over the steps."""
    capacities = tuple(max(step[b] for step in steps) for b in range(max(batch for batch, _ in GRAPH_LAYERS)))
    backends = backends or (backend,) * len(GRAPH_LAYERS)
    layers = []
    for layer, ((batch, q_len), kind) in enumerate(zip(GRAPH_LAYERS, backends, strict=True)):
        lengths = capacities[:batch]
        case = BatchCase(device, 1291 * layer + 57 + rank * 100003, q_len, lengths, rope_rows=max(lengths),
                         backend=kind)
        case.set_kv(steps[0][:batch])
        buffers = fx.make_buffers(device, batch)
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
    for step, kv_lens in enumerate(steps):
        failures, report = [], {}
        for case, _, _, _ in layers:
            if step:
                lengths = capacities[:case.batch]
                fx.refill_weights(case.weights, case.generator)
                case.layer_input.copy_(case.random_input())
                fresh = fx.make_batch_cache(device, case.generator, lengths)
                for name in fx.CACHE_FIELDS + ("kv_indices", "indexer_page_table"):
                    getattr(case.cache, name).copy_(getattr(fresh, name))
                del fresh
                fx.replicate_indexer_key_path(case.weights, case.cache, case.layer_input, lengths,
                                              fx.shared_seed(case.q_len, lengths, salt=step))
            case.set_kv(kv_lens[:case.batch])
            case.pristine = fx.snapshot_cache(case.cache)
        torch.cuda.synchronize()
        dist.barrier()
        graph.replay()
        torch.cuda.synchronize()
        for layer, (case, buffers, _, _) in enumerate(layers):
            check_call(case, buffers, config, failures, report,
                       tag=f"layer {layer} B={case.batch} {_kind(case.backend)} ")
        results.record(f"{name} step {step} kv={_short(kv_lens)}", failures)
    del graph, layers
    torch.cuda.empty_cache()


def run_variants(results, device, rank, context, backend="mega"):
    """Strided page tensors, non-default scales and the wait-deadline build."""
    scales = AttentionConfig(sm_scale=0.07, k_dequant_scale=1.5, v_dequant_scale=0.75,
                             ki_dequant_scale=1.25)
    for name, page_pad, q_len, kv_lens, config in (
        ("strided pages", 4096, 8, (8192, 2049, 131073, 8, 32769), AttentionConfig()),
        ("strided pages", 4096, 7, (2049, 8, 131073, 9) * 5, AttentionConfig()),
        ("scales", 0, 8, (131073, 2049, 8192) * 4, scales),
        ("wait_timeout_s=10", 0, 6, (32769, 129, 8, 2049, 524289, 9, 8192),
         AttentionConfig(wait_timeout_s=10.0)),
        ("wait_timeout_s=10", 0, 8, (32769, 129, 8, 2049) * 7, AttentionConfig(wait_timeout_s=10.0)),
    ):
        case = BatchCase(device, 4441 + page_pad + len(kv_lens) + rank * 100003, q_len, kv_lens,
                         page_pad=page_pad, backend=backend)
        buffers = fx.make_buffers(device, case.batch)
        runner, plan = case.prepare(context, buffers, config)
        run_once(plan)
        failures, report = [], {}
        check_call(case, buffers, config, failures, report)
        results.record(f"{name} B={case.batch} q={q_len} kv={_short(kv_lens)}", failures)
        del plan, runner, case


def run_context_parallel(results, device, rank, context, plain_context, config):
    """The mega kernels' context-parallel indexer mode: every call on the context with peer
    mappings against the references and bitwise equal to the same call on a context without
    them; the extension's peer-exchange call counters (one u64 per CTA at the region's offset in
    the TP4 workspace) advance once per call that uses the region, equally on every CTA; a
    one-request call below the threshold, every call of the 9-12 extension without a request in
    the mode and every call of a default instance without the mode (cp4_rule 0: 10-12, 17-32)
    leave them unchanged (the other request counts count every call on a context with peer
    mappings). The separate long builds (9-12, 17-32) run every call on the context with peer
    mappings too: against the references, bitwise equal to the default modules' call, and counting
    the calls that reach their rule (mega_attention.long_rule) and no other."""
    from inference.high_tps.msa_v1.mega_attention import _build as mega_build

    # The regions of csrc/common/kernel/include/tp4_multi_request_layout.hpp.
    region_offset = {"b1_2": 69206016, "b3_8": 75497472, "b13_16": 85983232, "b9_12": 104857600,
                     "b17_32": 123731968}
    workspace = context.workspace
    for index, (q_len, kv_lens) in enumerate(CONTEXT_PARALLEL + CONTEXT_PARALLEL_SHORT):
        long = index < len(CONTEXT_PARALLEL)
        case = BatchCase(device, 5557 * index + 23 + rank * 100003, q_len, kv_lens)
        failures, report = [], {}
        digests = gather_all(fx.indexer_key_path_digest(case.weights, case.cache, case.layer_input))
        if any(not torch.equal(d, digests[0]) for d in digests):
            failures.append("the replicated indexer key path differs between the ranks")
        buffers = fx.make_buffers(device, case.batch)
        extension = mega_build.extension_for(case.batch)
        module = mega_build.get_module(device.index, case.batch)
        words = workspace.peer_bytes(workspace.rank)
        offset = region_offset[extension.tree]
        counters = words[offset:offset + 8 * module.grid()].view(torch.int64)
        before = counters.clone()
        runner, plan = case.prepare(context, buffers, config)
        poison(buffers)
        run_once(plan)
        check_call(case, buffers, config, failures, report, "peer mappings: ")
        got = outputs(buffers, case.cache)
        advanced = counters - before
        no_mode = module.cp4_rule(case.batch)[0] == 0
        if no_mode or (not long and (case.batch == 1 or extension.tree == "b9_12")):
            if advanced.max() != 0:
                failures.append("a call of an instance without the mode, or without a request in it, advanced "
                                "the peer-exchange call counters")
        elif long and (advanced.min() != 1 or advanced.max() != 1):
            failures.append(f"peer-exchange call counters advanced by {advanced.min().item()}.."
                            f"{advanced.max().item()}, expected 1 on every CTA")
        del plan, runner
        fx.restore_cache(case.cache, case.pristine)
        poison(buffers)
        runner, plan = case.prepare(plain_context, buffers, config)
        run_once(plan)
        plain = outputs(buffers, case.cache)
        differing = [name for name in got if not torch.equal(got[name], plain[name])]
        if differing:
            failures.append(f"the context without peer mappings differs in {differing}")
        del plan, runner, plain
        if mega_build.LONG_FAMILY.by_tree[extension.tree].variant is not None:
            rule = mega_attention.long_rule(device.index, case.batch)
            in_mode = mega_attention.rule_selects(rule, case.kv_lens)
            fx.restore_cache(case.cache, case.pristine)
            poison(buffers)
            before = counters.clone()
            runner, plan = case.prepare(context, buffers, config, kind=LONG)
            run_once(plan)
            check_call(case, buffers, config, failures, report, "long variant: ")
            advanced = counters - before
            expected = 1 if in_mode else 0
            if advanced.min() != expected or advanced.max() != expected:
                failures.append(f"long variant: peer-exchange call counters advanced by "
                                f"{advanced.min().item()}..{advanced.max().item()}, expected {expected} on every CTA")
            long_outputs = outputs(buffers, case.cache)
            differing = [name for name in got if not torch.equal(got[name], long_outputs[name])]
            if differing:
                failures.append(f"the long variant differs from the default modules in {differing}")
            del plan, runner, long_outputs
        results.record(f"context-parallel B={case.batch} q={q_len} kv={_short(kv_lens)}", failures)
        del case, got


def run_layout(results, device, context, plain_context):
    """Every mega extension of both variants reports the same TP4 workspace size, which both
    contexts hold; every default module binds the rule of its instances (cp4_rule, DEFAULT_RULES);
    the long variant's modules of the trees it does not build are the default modules (whose rule
    mega_attention.long_rule reports), and its separate modules compile the context-parallel mode
    into every instance (cp4_rule, per request: one threshold for the 9-12 build, the build's
    MEGA_ATTENTION_CP4_MIN_PAGES at every request count of the 17-32 build), so the request counts
    with a graph per variant are those of the 9-12 extension whose default instance has no mode and
    every request count of the 17-32 extension."""
    from inference.high_tps.msa_v1.mega_attention import _build as mega_build

    sizes = {extension.tree: int(mega_build.get_extension_module(extension, device.index)
                                 .mt_workspace_bytes()) for extension in mega_build.EXTENSIONS}
    failures = []
    for extension in mega_build.LONG_FAMILY.extensions:
        module = mega_build.LONG_FAMILY.get_extension_module(extension, device.index)
        default = mega_build.get_extension_module(mega_build.BY_TREE[extension.tree], device.index)
        default_rules = {batch: tuple(default.cp4_rule(batch)) for batch in extension.batches}
        if default_rules != {batch: DEFAULT_RULES[batch] for batch in extension.batches}:
            failures.append(f"the default {extension.tree} module's cp4_rule: {default_rules}")
        if extension.variant is None:
            if module is not default:
                failures.append(f"the long variant of {extension.tree} is not the default module")
            if any(mega_attention.long_rule(device.index, batch) != default_rules[batch] for batch in extension.batches):
                failures.append(f"long_rule of {extension.tree} is not its default module's rule")
            continue
        sizes[f"{extension.tree}:{extension.variant}"] = int(module.mt_workspace_bytes())
        rules = {batch: (module.cp4_rule(batch), default.cp4_rule(batch)) for batch in extension.batches}
        if any(long_rule[0] <= 0 for long_rule, _ in rules.values()):
            failures.append(f"the long variant of {extension.tree} has instances without the mode: {rules}")
        if any(long_rule != default_rule for long_rule, default_rule in rules.values() if default_rule[0] > 0):
            failures.append(f"the variants of {extension.tree} disagree on the rule: {rules}")
        thresholds = {batch: tuple(rules[batch][0]) for batch in extension.batches}
        define = "-DMEGA_ATTENTION_CP4_MIN_PAGES="
        build = [int(d[len(define):]) for d in extension.defines if d.startswith(define)]
        if build and thresholds != {batch: (*build, True) for batch in extension.batches}:
            failures.append(f"the long {extension.tree} build's rules: {thresholds}, expected its "
                            f"MEGA_ATTENTION_CP4_MIN_PAGES {build} per request at every request count")
        if not build and (len(set(thresholds.values())) != 1 or not all(rule[1] for rule in thresholds.values())):
            failures.append(f"the long {extension.tree} build's rules: {thresholds}, expected one threshold "
                            f"per request at every request count")
    if len(set(sizes.values())) != 1:
        failures.append(f"the mega extensions disagree on the workspace size: {sizes}")
    if mega_attention.long_variant_batches(device.index) != (10, 11, 12, *range(17, 33)):
        failures.append(f"request counts with a graph per variant: "
                        f"{mega_attention.long_variant_batches(device.index)}, expected 10-12 and 17-32")
    for name, tp_context in (("peer mappings", context), ("plain", plain_context)):
        if tp_context.workspace.size < max(sizes.values()):
            failures.append(f"the {name} context's workspace ({tp_context.workspace.size} bytes) "
                            f"is smaller than the layout ({max(sizes.values())})")
    results.record("workspace layout and variants of the mega extensions", failures)


def run_rejections(results, device, rank, context, small_context, backend="mega", plain_context=None):
    """Operands outside the contract fail before reaching the kernel; the long variant needs the
    mega backend and a context with peer mappings."""
    failures = []
    case = BatchCase(device, 3301 + rank * 100003, 8, (2048, 4096, 8192) * 3)
    runner = create_attention_runner(weights=case.weights, tp_context=context, backend=backend)
    if plain_context is not None:
        for name, kwargs in (("the long variant on a context without peer mappings",
                              dict(tp_context=plain_context, backend="mega", variant="long")),
                             ("the long variant of the non-mega backend",
                              dict(tp_context=context, backend=None, variant="long")),
                             ("an unknown mega variant", dict(tp_context=context, backend="mega", variant="short"))):
            try:
                create_attention_runner(weights=case.weights, **kwargs)
            except ValueError:
                continue
            failures.append(f"{name} was accepted")
    buffers = fx.make_buffers(device, case.batch)
    bound = dict(q_len=8, layer_input=case.layer_input, positions=case.positions,
                 slot_mapping=case.slot_mapping, cos_sin_cache=case.cos_sin, cache=case.cache,
                 buffers=buffers, plan_info=case.plan_info)
    cache = case.cache
    small = fx.make_buffers(device, 2)
    changes = {
        "a page table without a row per request": dict(
            cache=dataclasses.replace(cache, kv_indices=cache.kv_indices[:-1].contiguous())),
        "a KV length past the page table": dict(
            cache=dataclasses.replace(cache, kv_indices=cache.kv_indices[:, :8].contiguous(),
                                      indexer_page_table=cache.indexer_page_table[:, :8].contiguous())),
        "outputs of another request count": dict(buffers=small),
        "the residual output aliasing the input": dict(
            buffers=dataclasses.replace(buffers, attention_residual=case.layer_input)),
        "int32 positions": dict(positions=case.positions.int()),
    }
    for name, change in changes.items():
        try:
            runner.prepare(**{**bound, **change})
        except ValueError:
            continue
        failures.append(f"{name} was accepted")
    wide = BatchCase(device, 3307 + rank * 100003, 8, (2048,) * 17)
    wide_buffers = fx.make_buffers(device, 17)
    for name, change in (
        ("a short output_scale (17 requests)", dict(
            buffers=dataclasses.replace(wide_buffers,
                                        output_scale=wide_buffers.output_scale[:8192]))),
        ("17 requests on a context of 8", dict(context=small_context)),
    ):
        try:
            other = create_attention_runner(weights=wide.weights,
                                            tp_context=change.get("context", context),
                                            backend=backend)
            other.prepare(q_len=8, layer_input=wide.layer_input, positions=wide.positions,
                          slot_mapping=wide.slot_mapping, cos_sin_cache=wide.cos_sin,
                          cache=wide.cache, buffers=change.get("buffers", wide_buffers),
                          plan_info=wide.plan_info)
        except ValueError:
            continue
        failures.append(f"{name} was accepted")
    for name, lengths in (("33 requests", [2048] * 33), ("a KV length below 8", [2048, 7])):
        try:
            create_batch_attention_plan(torch.tensor(lengths, dtype=torch.int32), device=device)
        except ValueError:
            continue
        failures.append(f"{name} was accepted")
    results.record("contract rejections", failures)
    del runner, case, wide


def _kind(backend):
    return "non-mega" if backend is None else backend


def runner_kwargs(kind):
    """The create_attention_runner arguments of a kind of call: a --backend name's backend, or
    the long variant of the mega backend."""
    return dict(backend="mega", variant="long") if kind == LONG else dict(backend=kind)


def _short(kv_lens):
    kv_lens = list(kv_lens)
    if len(set(kv_lens)) == 1:
        return f"{len(kv_lens)} x {kv_lens[0]}"
    return str(kv_lens) if len(kv_lens) <= 8 else f"{kv_lens[:6]} ... ({len(kv_lens)})"


def main(default_backend="mega"):
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=tuple(BACKENDS), default=default_backend)
    parser.add_argument("--quick", action="store_true", help="every third matrix case only")
    parser.add_argument("--strict-pair", action="store_true",
                        help="fail when a two-request call differs from its one-request calls")
    parser.add_argument("--cross-kind", choices=("auto", "on", "off"), default="auto",
                        help="interleave non-mega and mega calls on one context (auto: on for "
                             "the non-mega backend)")
    args = parser.parse_args()
    backend = BACKENDS[args.backend]
    cross_kind = args.cross_kind == "on" or (args.cross_kind == "auto" and backend is None)
    torch.backends.cuda.matmul.allow_tf32 = False
    rank = int(os.environ["RANK"])
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("gloo")
    assert dist.get_world_size() == WORLD
    port = os.environ["MASTER_PORT"]
    # One context for every request count: the extension serving 32 requests sizes the
    # workspace and resets every multi-token mailbox region once (also for the other kind's
    # modules in the cross-kind sections).
    # The mega context maps the peers' workspaces: its kernels for 1-2, 3-8, 9 and 13-16
    # requests then score long requests context-parallel (and short ones as without the mappings).
    context = create_attention_tp_context(backend=backend, group_id=f"attn-batch-test-{port}",
                                          max_tokens=256, peer_mappings=backend == "mega")
    small_context = create_attention_tp_context(backend=backend,
                                                group_id=f"attn-batch-small-{port}", max_tokens=64)
    plain_context = None
    if backend == "mega":
        plain_context = create_attention_tp_context(backend=backend,
                                                    group_id=f"attn-batch-plain-{port}",
                                                    max_tokens=256)
    config = AttentionConfig()
    results = Results(rank)
    cases = matrix_cases()
    try:
        if plain_context is not None:
            run_layout(results, device, context, plain_context)
        run_matrix(results, device, rank, context, config, cases[::3] if args.quick else cases,
                   backend)
        run_pair_equivalence(results, device, rank, context, args.strict_pair, backend)
        run_determinism(results, device, rank, context,
                        DETERMINISM[::2] if args.quick else DETERMINISM, backend)
        run_alternation(results, device, rank, context, config, backend)
        run_graph(results, device, rank, context, config, backend)
        if backend == "mega":
            run_alternation(results, device, rank, context, config, backend, calls=VARIANT_ALTERNATION)
            run_graph(results, device, rank, context, config, name="variant graph", backends=VARIANT_GRAPH,
                      steps=VARIANT_GRAPH_STEPS)
        if cross_kind:
            run_alternation(results, device, rank, context, config, backend, calls=CROSS_KIND)
            run_graph(results, device, rank, context, config, name="cross-kind graph",
                      backends=tuple((None, "mega")[layer % 2] for layer in range(len(GRAPH_LAYERS))))
        run_variants(results, device, rank, context, backend)
        if plain_context is not None:
            run_context_parallel(results, device, rank, context, plain_context, config)
        run_rejections(results, device, rank, context, small_context, backend, plain_context)
    finally:
        torch.cuda.synchronize()
        dist.barrier()
        small_context.close()
        if plain_context is not None:
            plain_context.close()
        context.close()
    if rank == 0:
        print("PASS" if not results.failed else f"FAIL: {results.failed}", flush=True)
    dist.destroy_process_group()
    assert not results.failed, results.failed


if __name__ == "__main__":
    main()
