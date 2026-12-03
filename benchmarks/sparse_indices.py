"""Deterministic sink/local sparse attention inputs for performance measurements."""

from itertools import groupby
import math

import numpy as np


TOKEN_CAPACITY = 2048
SINK_TOKENS = 16
LOCAL_TOKENS = 128
PREFERENCE_PROBABILITY = 0.9
HOTSPOT_LIFETIME = 64
HOTSPOT_FRACTION = 0.8
SEED_STRIDE = 1_000_003


def _draw(rng, values, count):
    if count == 0:
        return np.empty(0, dtype=np.int32)
    if count == len(values):
        return values.astype(np.int32, copy=False)
    return rng.choice(values, count, replace=False).astype(np.int32)


def _outside(rng, universe, excluded, count):
    """Draw from the complement by mapping sampled ranks to logical block IDs."""
    if count == 0:
        return np.empty(0, dtype=np.int32)
    excluded = np.unique(excluded)
    available = universe - len(excluded)
    if available <= TOKEN_CAPACITY:
        ranks = _draw(rng, np.arange(available, dtype=np.int32), count)
    else:
        ranks = rng.choice(available, count, replace=False)
    return (
        ranks
        + np.searchsorted(excluded - np.arange(len(excluded)), ranks, side="right")
    ).astype(np.int32)


class _DocumentSampler:
    def __init__(self, block_size, seed):
        if block_size not in (16, 128):
            raise ValueError("MSA uses block_size 16 or 128")
        self.block_size = block_size
        self.capacity = TOKEN_CAPACITY // block_size
        anchor_baseline = self.capacity / math.ceil(65536 / block_size)
        self.correlation = (0.4 - anchor_baseline) / (1 - anchor_baseline)
        self.rng = np.random.default_rng(seed)
        self.previous = None
        self.hotspots = np.empty(0, dtype=np.int32)

    def _advance_hotspots(self, universe, candidates):
        size = min(
            universe - len(candidates),
            int(HOTSPOT_FRACTION * self.correlation * self.capacity),
        )
        old = self.hotspots
        eligible = old[~np.isin(old, candidates)]
        kept = eligible[self.rng.random(len(eligible)) >= 1 / HOTSPOT_LIFETIME]
        if len(kept) > size:
            kept = _draw(self.rng, kept, size)
        excluded = np.union1d(candidates, old)
        need = size - len(kept)
        take = min(need, universe - len(excluded))
        added = _outside(self.rng, universe, excluded, take)
        if take < need:
            rest = np.setdiff1d(eligible, kept, assume_unique=True)
            added = np.concatenate((added, _draw(self.rng, rest, need - take)))
        self.hotspots = np.sort(np.concatenate((kept, added)))

    def sample(self, visible):
        block = self.block_size
        universe = (visible + block - 1) // block
        if universe <= self.capacity:
            self.previous = np.arange(universe, dtype=np.int32)
            return self.previous
        prior = (
            self.previous if self.previous is not None else np.empty(0, dtype=np.int32)
        )
        forced = np.array([universe - 1], dtype=np.int32)
        sink = np.arange((SINK_TOKENS + block - 1) // block, dtype=np.int32)
        local = np.arange((visible - LOCAL_TOKENS) // block, universe, dtype=np.int32)
        candidates = np.union1d(sink, local)
        self._advance_hotspots(universe, candidates)
        preferred = np.union1d(
            candidates[self.rng.random(len(candidates)) < PREFERENCE_PROBABILITY],
            forced,
        )
        quotas = [(False, self.capacity)]
        if self.previous is not None:
            # Reserve separate quotas for blocks kept from the previous row and new blocks.
            rate = self.correlation + (1 - self.correlation) * self.capacity / universe
            desired = rate * min(len(prior), self.capacity)
            intersection = math.floor(desired) + int(self.rng.random() < desired % 1)
            forced_old = int(prior[-1] == forced[0])
            minimum = max(forced_old, self.capacity - (universe - len(prior)))
            maximum = min(len(prior), self.capacity - (1 - forced_old))
            intersection = min(maximum, max(minimum, intersection))
            quotas = [(True, intersection), (False, self.capacity - intersection)]
        preferred_old = np.isin(preferred, prior, assume_unique=True)
        hotspot_old = np.isin(self.hotspots, prior, assume_unique=True)
        biased = np.union1d(candidates, self.hotspots)
        parts = []
        for old, quota in quotas:
            pref = preferred[preferred_old == old]
            if len(pref) > quota:
                must = forced[np.isin(forced, prior, assume_unique=True) == old]
                other = np.setdiff1d(pref, must, assume_unique=True)
                pref = np.concatenate((must, _draw(self.rng, other, quota - len(must))))
            hot = self.hotspots[hotspot_old == old]
            pref = np.concatenate(
                (pref, _draw(self.rng, hot, min(len(hot), quota - len(pref))))
            )
            need = quota - len(pref)
            if old:
                pool = np.setdiff1d(prior, biased, assume_unique=True)
                fill = _draw(self.rng, pool, min(need, len(pool)))
            else:
                excluded = np.union1d(prior, biased)
                fill = _outside(
                    self.rng, universe, excluded, min(need, universe - len(excluded))
                )
            if len(fill) < need:
                pool = candidates[np.isin(candidates, prior, assume_unique=True) == old]
                pool = np.setdiff1d(pool, pref, assume_unique=True)
                fill = np.concatenate((fill, _draw(self.rng, pool, need - len(fill))))
            parts.extend((pref, fill))
        self.previous = np.sort(np.concatenate(parts))
        return self.previous


def _generate(ranges, start, block_size, seed):
    sampler = _DocumentSampler(block_size, seed)
    rows = sum(end - begin for begin, end in ranges)
    indices = np.full((rows, sampler.capacity), -1, dtype=np.int32)
    lengths = np.empty(rows, dtype=np.int32)
    row = 0
    for begin, end in ranges:
        if not start <= begin <= end:
            raise ValueError("Expected ordered disjoint query ranges")
        for position in range(start, end):
            selected = sampler.sample(position + 1)
            if position >= begin:
                indices[row, : len(selected)] = selected
                lengths[row] = len(selected)
                row += 1
        start = end
    return indices, lengths


def inference_topk(query_lengths, kv_lengths, seed, block_size=16):
    """Start each request independently at its actual prefix length."""
    parts = []
    for request, (query, kv) in enumerate(zip(query_lengths, kv_lengths, strict=True)):
        if not 0 <= query <= kv:
            raise ValueError("Expected 0 <= Q <= KV")
        parts.append(
            _generate(
                [(kv - query, kv)], kv - query, block_size, seed + request * SEED_STRIDE
            )
        )
    return tuple(np.concatenate(items) for items in zip(*parts, strict=True))


def training_topk(case, seed=123):
    """Advance one sampler across skipped CP rows of each original document."""
    parts = []
    for document, fragments in groupby(
        case.fragments, key=lambda fragment: fragment.document_id
    ):
        ranges = [(f.local_begin, f.local_end) for f in fragments]
        parts.append(
            _generate(
                ranges, 0, case.sparse_spec.block_size, seed + document * SEED_STRIDE
            )
        )
    return tuple(np.concatenate(items) for items in zip(*parts, strict=True))
