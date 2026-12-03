"""Scenario manifests: six serving classes, anchor rows and the coverage matrix.

Ruler classes (one equal-weight geometric-mean term each; rows inside a class
carry production weights where a production distribution exists):

* ``decode``: one query per request, batches and KV lengths of the RL-rollout
  decode distribution (``benchmarks/inference/msa_v1/decode/cases.py``);
* ``mtp``: MTP verify, 2..16 queries per request on the same distribution;
* ``extend``: single-request chunked prefill on a paged prefix, chunk/KV tiers
  weighted by the per-request production prefill calls
  (``datas/inference/cases.py``), plus long-context rows up to 1M;
* ``prefill``: the production prefill benchmark selection (14805 calls);
* ``short_kv``: requests whose KV is shorter than 2048 tokens;
* ``mixed``: decode, MTP and extend requests (and idle ``q = 0`` requests) in
  one batch.

Class ``rl`` (requested by name, not part of the six) holds the RL target
steps: 64-512 requests over 32K-650K-token prefixes with 1-512 queries per
request (decode, MTP verify, short extend chunks and a mix), equal weight per
subclass.

Weight-0 rows are gate-only: they guard correctness and regressions but do not
enter the class mean. Anchor rows are the shapes today's per-shape entries
serve (the rows of their current rulers), in the layouts those entries take.
The coverage matrix lists the edge cases correctness tests sweep. Every row
is fully determined by its name (seeds derive from it).
"""

from __future__ import annotations

import hashlib
import random
from collections import defaultdict
from dataclasses import dataclass
from functools import cache

SCENARIO_CLASSES = ("decode", "mtp", "extend", "prefill", "short_kv", "mixed")
ANCHOR_OPS = ("q8kv8_decode", "q8kv4_decode", "q8kv8_prefill", "q8kv4_prefill", "indexer")
TIERS = ("smoke", "full")
MTP_QUERY_WEIGHTS = {2: 1, 3: 1, 4: 4, 8: 3, 16: 1}
EXTEND_QUERY_TIERS = (128, 512, 1024, 2048, 4096, 8192, 16384)
EXTEND_KV_TIERS = (32768, 65536, 131072, 262144)
LONG_CONTEXT_EXTENDS = ((128, 1 << 20), (2048, 1 << 19), (8192, 1 << 20), (16384, 1 << 20))
TOPK_MODE_BY_INDEX = ("uniform", "local", "shared", "mixed")
# RL target steps (class ``rl``, requested by name only): large batches over long
# prefixes with few queries per request, for decode, MTP verify, short extend
# chunks and a mix of the three.
RL_MAX_KV = 1 << 20
RL_DECODE_BATCHES = (64, 128, 256, 512)
RL_DECODE_PREFIXES = (32000, 128000, 300000, 650000)
RL_STEP_BATCHES = (64, 256, 512)
RL_VERIFY_PREFIXES = (128000, 650000)
RL_VERIFY_QUERIES = (2, 4, 8, 16)
RL_EXTEND_PREFIXES = (32000, 128000, 650000)
RL_EXTEND_QUERIES = (17, 64, 256, 512)
RL_MIXED_BATCHES = (128, 256)
RL_MIXED_MAX_PREFIX = 650000


@dataclass(frozen=True)
class Scenario:
    """One step of the manifest plus the layout knobs its inputs use.

    ``layout``/``page_mode``/``scale_order`` select the cache layout (see
    :mod:`.caches` and :mod:`.metadata`); ``kv_layout`` is ``paged`` or
    ``flat`` (flat attention KV through ``cu_seqlens_k``). ``topk_mode`` and
    ``topk_order`` shape attention TopK; ``distribution`` the index centers.
    """

    name: str
    kind: str
    q_lens: tuple[int, ...]
    kv_lens: tuple[int, ...]
    weight: float = 0.0
    tags: tuple[str, ...] = ()
    layout: str = "sglang"
    page_mode: str = "permuted"
    scale_order: str = "split"
    kv_layout: str = "paged"
    topk_mode: str = "uniform"
    topk_order: str = "score"
    distribution: str = "gaussian"

    @property
    def seed(self) -> int:
        digest = hashlib.sha256(self.name.encode("utf-8")).digest()
        return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)

    @property
    def batch_size(self) -> int:
        return len(self.q_lens)

    @property
    def total_q(self) -> int:
        return sum(self.q_lens)

    @property
    def max_kv(self) -> int:
        return max(self.kv_lens)

    def step(self, device="cuda", **kwargs):
        """Request metadata of this row (``make_step`` keyword overrides allowed)."""

        from tests.inference.msa_v2.unified.metadata import make_step

        options = dict(page_mode=self.page_mode, seed=self.seed)
        options.update(kwargs)
        return make_step(self.q_lens, self.kv_lens, device=device, **options)


def _decode_cases():
    from benchmarks.inference.msa_v1.decode.cases import (
        FULL_CASES,
        LOW_LATENCY_CASES,
        SMOKE_CASES,
        make_seq_lens,
    )

    smoke = {case.name for case in SMOKE_CASES}
    for case in FULL_CASES + LOW_LATENCY_CASES:
        lengths = tuple(int(x) for x in make_seq_lens(case).tolist())
        tier = "smoke" if case.name in smoke else "full"
        yield case.batch_size, case.nominal_seq_len, lengths, case.weight, tier


def _decode_rows():
    rows = []
    for batch, nominal, lengths, weight, tier in _decode_cases():
        tags = ("rl_rollout" if weight else "low_latency", tier)
        rows.append(Scenario(f"decode_b{batch}_s{nominal}", "decode", (1,) * batch, lengths, float(weight), tags))
    return rows


def _mtp_rows():
    total = sum(MTP_QUERY_WEIGHTS.values())
    rows = []
    for batch, nominal, lengths, weight, tier in _decode_cases():
        for q_len, share in MTP_QUERY_WEIGHTS.items():
            tags = ("rl_rollout" if weight else "low_latency", tier)
            rows.append(
                Scenario(
                    f"mtp_b{batch}_s{nominal}_q{q_len}",
                    "mtp",
                    (q_len,) * batch,
                    lengths,
                    weight * share / total,
                    tags,
                )
            )
    return rows


def _tier(value, tiers):
    for tier in tiers:
        if value <= tier:
            return tier
    return None


@cache
def _extend_weights():
    """Production prefill calls per (chunk tier, KV tier), split evenly over requests."""

    from datas.inference.cases import load_prefill_cases

    weights = defaultdict(float)
    for case in load_prefill_cases():
        for q_len, kv_len in zip(case.query_lens, case.final_kv_lens):
            if q_len < EXTEND_QUERY_TIERS[0] // 2:
                continue  # decode-sized requests belong to the decode/MTP classes
            q_tier = _tier(q_len, EXTEND_QUERY_TIERS) or EXTEND_QUERY_TIERS[-1]
            kv_tier = _tier(kv_len, EXTEND_KV_TIERS)
            if kv_tier is not None:
                weights[q_tier, kv_tier] += case.count / case.batch_size
    return dict(weights)


def _extend_rows():
    rows = []
    weights = _extend_weights()
    heaviest = sorted(weights, key=weights.get, reverse=True)[:8]
    for (q_tier, kv_tier), weight in sorted(weights.items()):
        # Representative KV: three quarters of the tier bound (the bucket middle).
        kv_len = max(q_tier + 128, kv_tier * 3 // 4)
        tier = "smoke" if (q_tier, kv_tier) in heaviest else "full"
        rows.append(
            Scenario(f"extend_q{q_tier}_k{kv_len}", "extend", (q_tier,), (kv_len,), weight, ("production", tier))
        )
    for q_len, kv_len in LONG_CONTEXT_EXTENDS:
        name = f"extend_q{q_len}_k{kv_len}"
        rows.append(Scenario(name, "extend", (q_len,), (kv_len,), 0.0, ("long_context", "full")))
    return rows


def _prefill_rows():
    from datas.inference.cases import load_prefill_benchmark_cases

    items = load_prefill_benchmark_cases()
    ranked = sorted(
        (item for item in items if item.is_representative),
        key=lambda item: item.representative_weight,
        reverse=True,
    )
    smoke = {item.case.case_id for item in ranked[:12]}
    rows = []
    for item in items:
        case = item.case
        tier = "smoke" if case.case_id in smoke else "full"
        rows.append(
            Scenario(
                case.case_id,
                "prefill",
                tuple(case.query_lens),
                tuple(case.final_kv_lens),
                float(item.representative_weight or 0),
                (*item.tags, tier),
            )
        )
    return rows


def _spread(name, count, low, high):
    rng = random.Random(name)
    return tuple(rng.randint(low, high) for _ in range(count))


def _short_rows():
    specs = (
        ("short_decode_b1_k1", (1,), (1,), "smoke"),
        ("short_decode_b1_k17", (1,), (17,), "full"),
        ("short_decode_b1_k2047", (1,), (2047,), "smoke"),
        ("short_decode_b8", (1,) * 8, _spread("short_decode_b8", 8, 1, 2047), "smoke"),
        ("short_decode_b64", (1,) * 64, _spread("short_decode_b64", 64, 1, 2047), "full"),
        ("short_mtp_b1_k4", (4,), (4,), "full"),
        ("short_mtp_b16", (4,) * 16, _spread("short_mtp_b16", 16, 4, 2047), "smoke"),
        ("short_mtp_b4_q8", (8,) * 4, (8, 100, 1000, 2040), "full"),
        ("short_prefill_k100", (100,), (100,), "full"),
        ("short_prefill_k2047", (2047,), (2047,), "smoke"),
        ("short_prefill_b4", (7, 129, 1000, 2000), (7, 129, 1000, 2000), "full"),
        ("short_extend_q64_k1500", (64,), (1500,), "full"),
        ("short_extend_q500_k2000", (500,), (2000,), "smoke"),
    )
    return [Scenario(name, "short_kv", q, k, 1.0, ("synthetic", tier)) for name, q, k, tier in specs]


def _mixed_rows():
    specs = (
        ("mixed_d31_e2048", (1,) * 31 + (2048,), _spread("mixed_d31", 31, 20000, 60000) + (32768,), "smoke"),
        ("mixed_d63q4_e8192", (4,) * 63 + (8192,), _spread("mixed_d63q4", 63, 8000, 40000) + (24576,), "smoke"),
        ("mixed_d7_e512_e1024", (1,) * 7 + (512, 1024), _spread("mixed_d7", 7, 2000, 100000) + (4096, 70000), "full"),
        ("mixed_idle", (1, 0, 4, 0, 1, 300), (5000, 1000, 9000, 77, 32000, 40000), "smoke"),
        ("mixed_odd_q", (1, 3, 5, 7, 9, 11, 13, 15), _spread("mixed_odd_q", 8, 1000, 50000), "full"),
        ("mixed_q8_prefill", (8,) * 16 + (16384,), _spread("mixed_q8", 16, 4000, 64000) + (16384,), "full"),
    )
    rows = [Scenario(name, "mixed", q, k, 1.0, ("synthetic", tier)) for name, q, k, tier in specs]
    rows.append(
        Scenario(
            "mixed_long_context",
            "mixed",
            (1, 1, 4, 4096),
            (1 << 20, 600000, 300000, 200000),
            0.0,
            ("long_context", "full"),
        )
    )
    return rows


def _rl_lengths(name, batch, prefix, q_len):
    """Final KV per request: the prefix jittered by +-25%, plus the step's queries."""

    rng = random.Random(name)
    return tuple(min(RL_MAX_KV, round(prefix * rng.uniform(0.75, 1.25)) + q_len) for _ in range(batch))


def _rl_rows():
    rows = []
    for batch in RL_DECODE_BATCHES:
        for prefix in RL_DECODE_PREFIXES:
            name = f"rl_decode_b{batch}_s{prefix}"
            rows.append(("decode", name, (1,) * batch, _rl_lengths(name, batch, prefix, 1)))
    for batch in RL_STEP_BATCHES:
        for prefix in RL_VERIFY_PREFIXES:
            for q_len in RL_VERIFY_QUERIES:
                name = f"rl_verify_b{batch}_s{prefix}_q{q_len}"
                rows.append(("verify", name, (q_len,) * batch, _rl_lengths(name, batch, prefix, q_len)))
    for batch in RL_STEP_BATCHES:
        for prefix in RL_EXTEND_PREFIXES:
            for q_len in RL_EXTEND_QUERIES:
                name = f"rl_extend_b{batch}_s{prefix}_q{q_len}"
                rows.append(("extend", name, (q_len,) * batch, _rl_lengths(name, batch, prefix, q_len)))
    for batch in RL_MIXED_BATCHES:
        name = f"rl_mixed_b{batch}"
        rng = random.Random(name)
        q_lens = tuple(rng.randint(1, RL_EXTEND_QUERIES[-1]) for _ in range(batch))
        # Prefixes log-uniform over the RL range.
        kv_lens = tuple(
            min(RL_MAX_KV, round(RL_DECODE_PREFIXES[0] * (RL_MIXED_MAX_PREFIX / RL_DECODE_PREFIXES[0]) ** rng.random()) + q)
            for q in q_lens
        )
        rows.append(("mixed", name, q_lens, kv_lens))
    counts = defaultdict(int)
    for sub, *_ in rows:
        counts[sub] += 1
    smoke = {"rl_decode_b128_s128000", "rl_verify_b64_s128000_q4", "rl_extend_b64_s32000_q64", "rl_mixed_b128"}
    # Equal weight per subclass (decode / verify / extend / mixed), uniform inside it.
    return [
        Scenario(name, "rl", q, k, 1.0 / counts[sub], (f"rl_{sub}", "smoke" if name in smoke else "full"))
        for sub, name, q, k in rows
    ]


_CLASS_ROWS = {
    "decode": _decode_rows,
    "mtp": _mtp_rows,
    "extend": _extend_rows,
    "prefill": _prefill_rows,
    "short_kv": _short_rows,
    "mixed": _mixed_rows,
    "rl": _rl_rows,
}


def ruler_scenarios(kind: str | None = None, *, tier: str = "full") -> list[Scenario]:
    """Rows of one class (or all six); ``tier="smoke"`` keeps a stable subset."""

    if tier not in TIERS:
        raise ValueError(f"tier must be one of {TIERS}")
    kinds = SCENARIO_CLASSES if kind is None else (kind,)
    rows = []
    for name in kinds:
        if name not in _CLASS_ROWS:
            raise ValueError(f"unknown scenario class {name}")
        rows.extend(row for row in _CLASS_ROWS[name]() if tier == "full" or "smoke" in row.tags)
    return rows


def class_weights(rows: list[Scenario]) -> dict[str, float]:
    """Row name -> weight normalized inside its class (gate-only rows map to 0)."""

    totals = defaultdict(float)
    for row in rows:
        totals[row.kind] += row.weight
    return {row.name: row.weight / totals[row.kind] if totals[row.kind] else 0.0 for row in rows}


# ---- anchors: today's ruler rows, in the layouts today's entries take -------

_RNG_D3V4 = random.Random(41)


def _mix(batch, low, high):
    return tuple(_RNG_D3V4.randint(low, high) for _ in range(batch))


# (batch, q_len, kv_len or per-request KV lengths, TopK mode index).
_DECODE_Q8 = (
    (1, 8, 4096, 0), (1, 8, 32768, 0), (1, 8, 131072, 0), (1, 8, 262144, 0), (1, 8, 32768, 2), (1, 8, 65536, 1),
    (2, 8, 32768, 0), (4, 8, 20480, 0), (8, 8, 32768, 0), (12, 8, _mix(12, 2048, 60000), 3), (16, 8, 32768, 0),
    (19, 8, 24576, 0), (20, 8, 16384, 0), (20, 8, _mix(20, 2048, 40000), 3), (24, 8, _mix(24, 2048, 40000), 3),
    (32, 8, _mix(32, 2048, 40000), 3), (36, 8, _mix(36, 2048, 40000), 3), (40, 8, 12288, 0),
    (48, 8, _mix(48, 2048, 30000), 3), (56, 8, 16384, 0), (64, 8, _mix(64, 2048, 30000), 3),
    (80, 8, _mix(80, 2048, 20000), 3), (96, 8, 8192, 0), (128, 8, _mix(128, 2048, 16000), 3),
)
_DECODE_Q16 = (
    (1, 16, 32768, 0), (1, 16, 262144, 0), (8, 16, 32768, 1), (19, 16, 24576, 0), (20, 16, _mix(20, 2048, 40000), 3),
    (32, 16, 32768, 2), (48, 16, _mix(48, 2048, 30000), 3), (128, 16, 4096, 0),
    (1, 16, 4096, 0), (1, 16, 131072, 0), (1, 16, 65536, 1), (2, 16, 32768, 2),
)
_DECODE_CHECKS = (
    (3, 8, (513, 4000, 77), 3), (5, 8, (16, 8, 300, 129, 128), 3), (1, 16, (16,), 3), (2, 8, (130, 129), 0),
    (33, 16, 4096, 3), (6, 16, (70000, 3000, 16, 17, 255, 256), 1), (64, 8, 1000, 3),
    # Plans of 129+ requests: today's Q8KV8 decode serves them with the paged prefill kernel.
    (130, 16, 4096, 1), (160, 8, 8192, 0), (256, 8, 2048, 3),
)
_Q8KV4_DECODE_ONLY = (
    (1, 1, 32768, 0), (1, 4, 65536, 0), (4, 1, (1, 2, 3, 4), 3), (3, 5, (5, 9, 130), 3), (2, 7, (64, 4096), 0),
)
# (q_lens, kv_lens, TopK mode index): flat prefill rows beyond the production selection.
_PREFILL_EXTRA = (
    ((2100,), (2100,), 0), ((64,), (4096,), 0), ((300,), (40000,), 0), ((23, 5, 61), (789, 101, 1727), 0),
    ((127, 128, 129), (51073, 51209, 51523), 2), ((40, 40, 40), (30000, 4000, 20000), 3),
    ((0, 7, 0, 3), (1, 17, 129, 33), 3), ((3,) * 130, (40,) * 130, 0), ((7,), (17,), 3), ((65,), (193,), 0),
    ((7, 19, 2), (513, 771, 145), 3), ((1, 1, 1, 1), (16, 4096, 33, 1), 0), ((512, 513), (512, 70000), 3),
    ((8,), (60000,), 0), ((1,), (65535,), 0), ((128,), (65000,), 0), ((16, 16), (30000, 30000), 1),
    ((32,), (131071,), 0), ((4, 4, 4, 4), (16383, 16383, 16383, 16383), 3), ((160,), (270000,), 0),
    ((1100,), (270000,), 3), ((16384,), (84480,), 2), ((1626,), (93146,), 1), ((338,), (74578,), 2),
)
_INDEXER_LADDER = (4096, 20480, 32768, 65536, 131072, 262144)
# (q_len, kv_len, distribution) on one request.
_INDEXER_ROWS = tuple((q, kv, "gaussian") for q in (8, 16) for kv in _INDEXER_LADDER) + (
    (2, 32768, "gaussian"), (4, 65536, "gaussian"), (8, 32768, "clustered"), (172, 54444, "gaussian"),
    (334, 86222, "gaussian"), (1626, 93146, "gaussian"),
    *((8, kv, "gaussian") for kv in (5000, 11000, 23000, 37000, 52000, 77000, 99000, 140000, 190000, 250000)),
    (8, 131072, "clustered"), (16, 131072, "clustered"), (2, 20000, "gaussian"), (4, 60000, "gaussian"),
    (16384, 27136, "gaussian"), (16384, 47744, "gaussian"), (16384, 84480, "gaussian"), (16384, 84480, "clustered"),
    (1404, 46844, "gaussian"), (1624, 18007, "gaussian"), (338, 74578, "gaussian"), (172, 55339, "gaussian"),
    (182, 17718, "gaussian"), (348, 131547, "gaussian"), (4096, 60000, "gaussian"), (8192, 120000, "gaussian"),
    (2, 4096, "clustered"), (16, 2048, "gaussian"), (8, 33000, "clustered"), (6, 4097, "gaussian"),
    (64, 8193, "clustered"), (2, 2050, "gaussian"), (8, 2056, "gaussian"), (8, 300000, "gaussian"),
    (10, 9000, "clustered"), (12, 70000, "gaussian"), (14, 4097, "gaussian"), (16, 262144, "clustered"),
    (2048, 4100, "clustered"), (1000, 300000, "gaussian"),
)


def _decode_anchor(op, batch, q_len, kv, mode, tags):
    lengths = (kv,) * batch if isinstance(kv, int) else tuple(kv)
    label = kv if isinstance(kv, int) else f"mix{sum(lengths) % 100003}"
    return Scenario(
        f"anchor_{op}_b{batch}_q{q_len}_k{label}_m{mode}",
        "anchor",
        (q_len,) * batch,
        lengths,
        tags=(op, *tags),
        layout="separate",
        scale_order="natural",
        topk_mode=TOPK_MODE_BY_INDEX[mode],
    )


@cache
def _anchor_rows(op):
    rows = []
    if op in ("q8kv8_decode", "q8kv4_decode"):
        specs = [(spec, ("timed",)) for spec in _DECODE_Q8 + _DECODE_Q16]
        specs += [(spec, ("check",)) for spec in _DECODE_CHECKS]
        if op == "q8kv4_decode":
            specs += [(spec, ("check",)) for spec in _Q8KV4_DECODE_ONLY]
        rows += [_decode_anchor(op, *spec, tags) for spec, tags in specs]
        for batch, nominal, lengths, weight, _ in _decode_cases():
            rows.append(
                Scenario(
                    f"anchor_{op}_formal_b{batch}_s{nominal}",
                    "anchor",
                    (8,) * batch,
                    lengths,
                    float(weight),
                    (op, "formal"),
                    layout="separate",
                    scale_order="natural",
                )
            )
    elif op in ("q8kv8_prefill", "q8kv4_prefill"):
        for row in _prefill_rows():
            rows.append(
                Scenario(
                    f"anchor_{op}_{row.name}",
                    "anchor",
                    row.q_lens,
                    row.kv_lens,
                    row.weight,
                    (op, "production"),
                    layout="separate",
                    scale_order="natural",
                    kv_layout="flat",
                )
            )
        for q_lens, kv_lens, mode in _PREFILL_EXTRA:
            rows.append(
                Scenario(
                    f"anchor_{op}_b{len(q_lens)}_q{'_'.join(map(str, q_lens[:4]))}_k{'_'.join(map(str, kv_lens[:4]))}",
                    "anchor",
                    q_lens,
                    kv_lens,
                    tags=(op, "edge"),
                    layout="separate",
                    scale_order="natural",
                    kv_layout="flat",
                    topk_mode=TOPK_MODE_BY_INDEX[mode],
                )
            )
    elif op == "indexer":
        for q_len, kv_len, distribution in dict.fromkeys(_INDEXER_ROWS):
            rows.append(
                Scenario(
                    f"anchor_indexer_q{q_len}_k{kv_len}_{distribution}",
                    "anchor",
                    (q_len,),
                    (kv_len,),
                    tags=("indexer",),
                    layout="separate",
                    page_mode="contiguous",
                    scale_order="natural",
                    distribution=distribution,
                )
            )
    else:
        raise ValueError(f"op must be one of {ANCHOR_OPS}")
    return tuple(rows)


def anchor_scenarios(op: str) -> list[Scenario]:
    """Rows today's per-shape entry for ``op`` serves, in the layout it takes."""

    return list(_anchor_rows(op))


# ---- coverage matrix for correctness tests ------------------------------------

_COVERAGE = (
    # name, q_lens, kv_lens, tier
    ("cov_decode_q1_k1", (1,), (1,), "smoke"),
    ("cov_decode_q1_block_edges", (1,) * 6, (15, 16, 17, 127, 128, 129), "smoke"),
    ("cov_mtp_q2_k2", (2,), (2,), "full"),
    ("cov_mtp_q3_odd", (3,) * 5, (3, 33, 2047, 2049, 40001), "smoke"),
    ("cov_mtp_q5", (5,) * 3, (5, 4096, 70001), "full"),
    ("cov_mtp_q7_page_edges", (7,) * 4, (127, 128, 129, 256), "full"),
    ("cov_mtp_q9", (9,) * 2, (2056, 9000), "full"),
    ("cov_mtp_q15", (15,) * 3, (15, 2048, 33000), "full"),
    ("cov_mtp_q1_to_16", tuple(range(1, 17)), tuple(1000 + 997 * q for q in range(1, 17)), "smoke"),
    ("cov_decode_b129", (1,) * 129, _spread("cov_decode_b129", 129, 1, 20000), "smoke"),
    ("cov_decode_b257_q4", (4,) * 257, _spread("cov_decode_b257", 257, 4, 9000), "full"),
    ("cov_rows_2048", (16,) * 128, _spread("cov_rows_2048", 128, 16, 6000), "full"),
    ("cov_rows_2049", (16,) * 128 + (1,), _spread("cov_rows_2049", 129, 16, 6000), "full"),
    ("cov_idle_requests", (0, 1, 0, 0, 3, 0), (1, 40, 2048, 5000, 7, 100), "smoke"),
    ("cov_all_idle", (0, 0), (5, 100), "smoke"),
    ("cov_extend_q17", (17,), (4096 + 17,), "smoke"),
    ("cov_extend_q127_q128_q129", (127, 128, 129), (5000, 128, 8000), "full"),
    ("cov_extend_chunks", (128, 1024, 4096), (128 + 8192, 1024 + 30000, 4096 + 4096), "smoke"),
    ("cov_extend_q16384", (16384,), (16384 + 16384,), "full"),
    ("cov_prefill_full", (2049,), (2049,), "smoke"),
    ("cov_short_kv", (1, 4, 2, 7), (2, 2047, 1000, 7), "smoke"),
    ("cov_mixed", (1, 4, 16, 0, 600, 3), (100000, 2000, 50000, 3, 1600, 9), "smoke"),
    ("cov_kv_1m_decode", (1, 4), (1 << 20, (1 << 20) - 3), "full"),
    ("cov_kv_1m_extend", (512,), (1 << 20,), "full"),
)
_COVERAGE_KNOBS = (
    # layout, page_mode, scale_order, topk_mode, topk_order, distribution
    ("shared_row", "permuted", "split", "uniform", "score", "gaussian"),
    ("separate", "shared_prefix", "natural", "mixed", "ascending", "clustered"),
    ("shared_row", "gapped", "natural", "local", "descending", "gaussian"),
    ("separate", "permuted", "split", "shared", "ascending", "gaussian"),
    ("shared_row", "shared_prefix", "split", "mixed", "score", "clustered"),
    ("separate", "gapped", "split", "uniform", "descending", "gaussian"),
    ("shared_row", "contiguous", "natural", "shared", "score", "gaussian"),
)


def coverage_scenarios(tier: str = "smoke") -> list[Scenario]:
    """Edge-case rows; layout, page mode, scale order and TopK knobs rotate per row."""

    if tier not in TIERS:
        raise ValueError(f"tier must be one of {TIERS}")
    rows = []
    for index, (name, q_lens, kv_lens, row_tier) in enumerate(_COVERAGE):
        if tier == "smoke" and row_tier != "smoke":
            continue
        layout, page_mode, scale_order, mode, order, distribution = _COVERAGE_KNOBS[index % len(_COVERAGE_KNOBS)]
        rows.append(
            Scenario(
                name,
                "coverage",
                q_lens,
                kv_lens,
                tags=(row_tier,),
                layout=layout,
                page_mode=page_mode,
                scale_order=scale_order,
                topk_mode=mode,
                topk_order=order,
                distribution=distribution,
            )
        )
    return rows


__all__ = [
    "ANCHOR_OPS",
    "SCENARIO_CLASSES",
    "Scenario",
    "anchor_scenarios",
    "class_weights",
    "coverage_scenarios",
    "ruler_scenarios",
]
