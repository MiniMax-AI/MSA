"""Independent reference of the rank-0 multi-request indexer (one call of N = 8 B tokens).

Per request b (rows 8 b .. 8 b + 7 = positions past_b .. past_b + 7, resident id rid_b, pages of block-table row rid_b)
the call computes what the single-request indexer computes for one request, on the request's own context:

* the index projection ``BF16(xq @ [Wq; Wk]^T)`` of the MXFP8 image of the normalized rows (FP64 exact sum, one
  rounding), certified per element by the midpoint rule where the BF16 values differ;
* the index Q rows (Gemma RMSNorm + RoPE at the request's positions) and their NVFP4 Q image, the roped K rows into
  the request's raw-key ring and, when the step completes a block, that block's compressed index keys at the block's
  page slot;
* each token's block selection from the clamped FP16 scores, with forced blocks and lowest block id first on ties;
* the 23 selection records of a token (owner counts, (owner, slot)-sorted u16 slots, publication epoch);
* the owner role: attention rows summed over the eight source partials in source order in FP32, the residual rows
  BF16(x + r), and the MoE all-gather packet of the header-generation format with its read rule, for building stale
  banks in B-evolution tests.

The functions take plain tensors (CPU or GPU) and never call the kernel under test. Arithmetic shared with the
single-request indexer reuses ``ia_moe_q8_dcp8_reference`` (gemma_norm, rope, NVFP4 codec, compression, keys).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from tests.inference.high_tps.msa_v2 import ia_moe_q8_dcp8_reference as ref

TOKENS = 8
INDEX_HEADS = 16
INDEX_DIM = 128
INDEX_ROWS = (INDEX_HEADS + 1) * INDEX_DIM  # 2176
BLOCK_TOKENS = 16
PAGE_BLOCKS = 32
RING = 32
TOP_K = 128
LONG_MIN_BLOCKS = 8192
SPLIT_MIN_BLOCKS = 4096
SPLIT_MAX_TOKENS = 16
SEL_RECORDS = 23
SEL_SLOTS = 6
SCORE_MARGIN = 2.0 ** -10  # one FP16 rounding: the kernel's score of a block lies within it of the exact score
SCORE_FLOOR = 2.0 ** -14  # the margin's floor, relative to the largest |score| of the token's window
WORLD = 8
PACKET_DATA = 8  # data records of one all-gather page (8 bf16 rows each)
PAGE_ROWS = 64


# ------------------------------------------------------------------------------------------------ request geometry
def token_blocks(past: int, t: int) -> int:
    """Blocks visible to row t of a request (position past + t)."""

    return (past + t + BLOCK_TOKENS) // BLOCK_TOKENS


def request_blocks(past: int) -> int:
    return (past + TOKENS + BLOCK_TOKENS - 1) // BLOCK_TOKENS


def token_path(past: int, t: int, n_tokens: int) -> str:
    """'trivial' (C <= 128), 'compact', 'quarter' (4096 <= C <= 8192 in calls of <= 16 tokens), 'streaming' (C > 8192)."""

    c = token_blocks(past, t)
    if c > LONG_MIN_BLOCKS:
        return "streaming"
    if n_tokens <= SPLIT_MAX_TOKENS and c >= SPLIT_MIN_BLOCKS:
        return "quarter"
    return "compact" if c > TOP_K else "trivial"


def histogram_rows(past: int) -> list[bool]:
    """Rows whose coarse / fine histograms SCORE counts (and TOPK clears): 128 < C <= 8192."""

    return [TOP_K < token_blocks(past, t) <= LONG_MIN_BLOCKS for t in range(TOKENS)]


def group_max_rows(past: int) -> bool:
    """Some row streams: SCORE writes the group maxima of all eight rows (TOPK clears them)."""

    return token_blocks(past, TOKENS - 1) > LONG_MIN_BLOCKS


def block_slot(block_table: torch.Tensor, rid: int, block: int) -> int:
    """Cache slot of block ``block`` of request ``rid``: page * 32 + block % 32."""

    page = int(block_table[rid, block // PAGE_BLOCKS])
    if page < 0:
        raise ValueError(f"request {rid} block {block}: page not allocated")
    return page * PAGE_BLOCKS + block % PAGE_BLOCKS


def gather_blocks(pool: torch.Tensor, block_table: torch.Tensor, rid: int, blocks: int) -> torch.Tensor:
    """The request's blocks 0 .. blocks - 1 of a [32 S, ...] pool, in logical order."""

    slots = torch.tensor([block_slot(block_table, rid, b) for b in range(blocks)], dtype=torch.long)
    return pool[slots.to(pool.device)]


# ---------------------------------------------------------------------------------------------- index projection
def index_matrix(wq: torch.Tensor, wq_scales: torch.Tensor, wk: torch.Tensor, wk_scales: torch.Tensor) -> torch.Tensor:
    """The dequantized [Wq; Wk] (FP32 [2176, 7168])."""

    return torch.cat([ref.mx_dequant(wq, wq_scales), ref.mx_dequant(wk, wk_scales)])


def projection_exact(xq: torch.Tensor, matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(exact FP64 [n, 2176], |.| mass FP64) of the dequantized activation rows xq [n, 7168] against ``matrix``."""

    return xq.double() @ matrix.double().T, xq.double().abs() @ matrix.double().abs().T


def projection_failures(got: torch.Tensor, exact: torch.Tensor, mass: torch.Tensor) -> torch.Tensor:
    """Mask of BF16 results not certified against the FP64 sum: equal to BF16(FP32(exact)), or within one BF16 step
    of it with the exact value within mass x 2^-16 of the midpoint of the two BF16 neighbours (an FP32 chain rounding
    twice)."""

    want = exact.float().bfloat16()
    miss = got != want
    out = torch.zeros_like(miss)
    if bool(miss.any()):
        g, w = got[miss].double(), want[miss].double()
        mid = (g + w) * 0.5
        cert = ((g - w).abs() <= w.abs() * 2.0 ** -7) & ((exact[miss] - mid).abs() <= mass[miss] * 2.0 ** -16)
        out[miss] = ~cert
    return out


# ------------------------------------------------------------------------------------- Q image, K ring, compression
def head_rows(qk: torch.Tensor, q_gamma: torch.Tensor, k_gamma: torch.Tensor, rope: torch.Tensor,
              past: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(Q rows FP32 [128, 128] (row 16 t + head), K rows BF16 [8, 128]) of one request's BF16 projection [8, 2176]."""

    cos, sin = rope[past:past + TOKENS, :32], rope[past:past + TOKENS, 32:]
    q = ref.index_head_rows(qk[:, :INDEX_HEADS * INDEX_DIM].float().reshape(TOKENS, INDEX_HEADS, INDEX_DIM),
                            q_gamma, cos[:, None], sin[:, None]).reshape(TOKENS * INDEX_HEADS, INDEX_DIM)
    k = ref.index_head_rows(qk[:, INDEX_HEADS * INDEX_DIM:].float(), k_gamma, cos, sin).bfloat16()
    return q, k


def q_image(q_rows: torch.Tensor) -> torch.Tensor:
    """NVFP4 Q image bytes [9216]: codes as [K32 chunk 4][row 128][16 B], then the scales [row 128][8 B]."""

    codes, scales = ref.nvfp4_encode(q_rows)
    return torch.cat([codes.view(128, 4, 16).permute(1, 0, 2).reshape(-1), scales.reshape(-1)])


def q_image_values(image: torch.Tensor) -> torch.Tensor:
    codes = image[:8192].view(4, 128, 16).permute(1, 0, 2).reshape(128, 64)
    return ref.nvfp4_decode(codes, image[8192:].view(128, 8))


@dataclass
class CacheUpdate:
    ring_rows: dict[int, torch.Tensor]       # ring slot -> BF16 [128]
    block: int | None                        # completed block of the step (None: none)
    slot: int | None                         # its cache slot
    codes: torch.Tensor | None               # [4, 64]
    scales: torch.Tensor | None              # [4, 8]


def cache_update(ring_before: torch.Tensor, k_rows: torch.Tensor, past: int, compress_query: torch.Tensor,
                 block_table: torch.Tensor, rid: int) -> CacheUpdate:
    """The step's writes of one request: ring rows (past + t) mod 32 and, when past % 16 >= 8, block past // 16."""

    ring = ring_before.clone()
    rows = {}
    for t in range(TOKENS):
        s = (past + t) % RING
        ring[s] = k_rows[t]
        rows[s] = k_rows[t]
    if past % BLOCK_TOKENS < TOKENS:
        return CacheUpdate(rows, None, None, None, None)
    block = past // BLOCK_TOKENS
    src = torch.stack([ring[(block * BLOCK_TOKENS + i) % RING] for i in range(BLOCK_TOKENS)]).float()
    codes, scales = ref.compress_block(src, compress_query.float())
    return CacheUpdate(rows, block, block_slot(block_table, rid, block), codes, scales)


# ---------------------------------------------------------------------------------------------------- selection
def request_keys(q_values: torch.Tensor, ki_codes: torch.Tensor, ki_scales: torch.Tensor, block_table: torch.Tensor,
                 rid: int, past: int) -> torch.Tensor:
    """Descending keys int64 [8, blocks] of one request from its paged index keys (pool [32 S, 4, 64] / [.., 4, 8])."""

    blocks = request_blocks(past)
    codes = gather_blocks(ki_codes, block_table, rid, blocks)
    scales = gather_blocks(ki_scales, block_table, rid, blocks)
    return ref.selection_keys_fp16(q_values, codes, scales, blocks)


def request_scores(q_values: torch.Tensor, ki_codes: torch.Tensor, ki_scales: torch.Tensor, block_table: torch.Tensor,
                   rid: int, past: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(exact scores FP64 [8, blocks], descending keys int64 [8, blocks] as ``request_keys``) of one request: per token
    and block the maximum over the 16 heads and the four centroids of the FP64 dot product, times the score scale."""

    blocks = request_blocks(past)
    codes = gather_blocks(ki_codes, block_table, rid, blocks)
    scales = gather_blocks(ki_scales, block_table, rid, blocks)
    best = ref.index_score_maxima(q_values, codes, scales, blocks)
    return best * ref.TP7_SCORE_SCALE, ref.fp16_score_keys(best)


def expected_ids(keys: torch.Tensor, past: int, t: int, force_begin: int, force_end: int) -> torch.Tensor:
    return ref.select_blocks(keys[t], token_blocks(past, t), force_begin, force_end)


def selection_failure(actual: torch.Tensor, keys: torch.Tensor, past: int, t: int, force_begin: int,
                      force_end: int) -> str | None:
    """Check ascending IDs with the forced window and lowest-ID tie breaking at the FP16 cutoff."""
    expected = expected_ids(keys, past, t, force_begin, force_end)
    if torch.equal(actual.to(expected.device), expected):
        return None
    visible = token_blocks(past, t)
    if visible <= TOP_K:
        return "trivial selection differs"
    nb, ne, _ = ref.force_plan(visible, force_begin, force_end)
    if not (set(range(nb)) | set(range(ne, visible))).issubset(actual.tolist()):
        return "forced window missing"
    return "selection differs from the FP16 key order"


def selection_margin_failure(actual: torch.Tensor, scores: torch.Tensor, past: int, t: int, force_begin: int,
                             force_end: int, margin: float = SCORE_MARGIN) -> str | None:
    """None when ``actual`` (ascending block ids of token t) is a correct selection for scores known up to ``margin``:
    every visible block when C <= 128, else 128 ascending visible ids holding the forced window whose other blocks are
    the best of the window [nb, ne) up to the margin. ``scores``: the exact FP64 scores [8, blocks]; each block's score
    may be off by margin x max(|score|, SCORE_FLOOR x the window's largest |score|), so a block left out may outscore a
    chosen one by at most the sum of their two margins (ties and near ties within one FP16 rounding are free)."""

    visible = token_blocks(past, t)
    a = actual.long().cpu()
    if visible <= TOP_K:
        return None if torch.equal(a, torch.arange(visible)) else "trivial selection differs"
    if a.numel() != TOP_K or bool((a[1:] <= a[:-1]).any()) or int(a.min()) < 0 or int(a.max()) >= visible:
        return "selection is not 128 ascending visible ids"
    nb, ne, needed = ref.force_plan(visible, force_begin, force_end)
    forced = set(range(nb)) | set(range(ne, visible))
    chosen = set(a.tolist())
    if not forced <= chosen:
        return "forced window missing"
    free = sorted(chosen - forced)
    if len(free) != needed:
        return "wrong number of free blocks"
    rest = sorted(set(range(nb, ne)) - set(free))
    if not free or not rest:
        return None
    e = scores[t, nb:ne].double().cpu()
    if not bool(torch.isfinite(e).all()):
        return "a block of the window has a non-finite exact score"
    tol = margin * e.abs().clamp_min(SCORE_FLOOR * float(e.abs().max()))
    f, r = torch.tensor(free) - nb, torch.tensor(rest) - nb
    worst_chosen, best_left = float((e[f] + tol[f]).min()), float((e[r] - tol[r]).max())
    if best_left > worst_chosen:
        return f"a block left out outscores a chosen one beyond the score margin ({best_left:.6g} > {worst_chosen:.6g})"
    return None


def selection_records(ids: torch.Tensor, visible: int, epoch: int) -> torch.Tensor:
    """The 23 records int32 [23, 4] of one token (identical for the seven attention ranks): record 0 = per-owner
    counts (owner = id & 7, bytes of words 0..1), count | visible << 8, epoch; records 1..22 = six u16 local slots
    (id >> 3) each, sorted by (owner, slot), zero padded, epoch in word 3."""

    ids = [int(i) for i in ids.tolist() if int(i) >= 0]
    counts = [0] * WORLD
    for i in ids:
        counts[i & 7] += 1
    slots = [i >> 3 for i in sorted(ids, key=lambda i: ((i & 7) << 24) | (i >> 3))]
    slots += [0] * (SEL_SLOTS * (SEL_RECORDS - 1) - len(slots))
    out = torch.zeros((SEL_RECORDS, 4), dtype=torch.int64)
    out[0, 0] = sum(counts[r] << (8 * r) for r in range(4))
    out[0, 1] = sum(counts[4 + r] << (8 * r) for r in range(4))
    out[0, 2] = len(ids) | (visible << 8)
    for r in range(1, SEL_RECORDS):
        s = slots[SEL_SLOTS * (r - 1):SEL_SLOTS * r]
        out[r, 0] = s[0] | (s[1] << 16)
        out[r, 1] = s[2] | (s[3] << 16)
        out[r, 2] = s[4] | (s[5] << 16)
    out[:, 3] = epoch
    return torch.where(out >= 2 ** 31, out - 2 ** 32, out).to(torch.int32)


# ------------------------------------------------------------------------------------------------- owner role
def owner_rows(partials: torch.Tensor) -> torch.Tensor:
    """BF16 sum over sources in order 0 .. 7, FP32 round-to-nearest after each add (partials BF16 [8, ...])."""

    acc = torch.zeros(partials.shape[1:], dtype=torch.float32, device=partials.device)
    for src in range(partials.shape[0]):
        acc = acc + partials[src].float()
    return acc.bfloat16()


def residual_rows(x: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    """BF16(FP32(x) + FP32(r)) per element (the rows the attention NORM of ranks 1..7 also forms)."""

    return (x.float() + residual.float()).bfloat16()


def packet_records(rows: torch.Tensor, epoch: int, generation: int) -> torch.Tensor:
    """One all-gather page in the header-generation format: rows BF16 [64] -> 32-bit words (int64 [9, 4]). Data record r holds rows
    8 r .. 8 r + 7 with bit 31 of word 3 replaced by the generation (the displaced sign bit goes to header word 0
    bit r); the header is (sign bits, generation, 0, epoch)."""

    bits = rows.contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
    out = torch.zeros((PACKET_DATA + 1, 4), dtype=torch.int64)
    signs = 0
    for r in range(PACKET_DATA):
        b = bits[8 * r:8 * r + 8]
        words = [int(b[2 * i]) | (int(b[2 * i + 1]) << 16) for i in range(4)]
        signs |= ((words[3] >> 31) & 1) << r
        words[3] = (words[3] & 0x7FFFFFFF) | (generation << 31)
        out[r] = torch.tensor(words)
    out[PACKET_DATA] = torch.tensor([signs, generation, 0, epoch])
    return out


def read_packet(records: torch.Tensor, epoch: int) -> torch.Tensor | None:
    """The header-generation read rule: rows BF16 [64] when the header carries ``epoch`` and every data record carries
    the header's generation, else None (not ready / stale)."""

    rec = records.to(torch.int64) & 0xFFFFFFFF
    signs, generation, _, ep = (int(v) for v in rec[PACKET_DATA])
    if ep != epoch:
        return None
    halves = []
    for r in range(PACKET_DATA):
        words = [int(v) for v in rec[r]]
        if (words[3] >> 31) != generation:
            return None
        words[3] = (words[3] & 0x7FFFFFFF) | (((signs >> r) & 1) << 31)
        for w in words:
            halves += [w & 0xFFFF, w >> 16]
    h = torch.tensor(halves, dtype=torch.int64)
    return torch.where(h >= 2 ** 15, h - 2 ** 16, h).to(torch.int16).view(torch.bfloat16)


def derived_generation(epoch: int) -> int:
    """The single-request module's generation rule, a function of the epoch (not valid under changing token counts)."""

    return ((epoch + 1) >> 1) & 1


def stale_bank(rows_old: torch.Tensor, epoch: int, header_generation: int) -> torch.Tensor:
    """A bank left by a write four calls back (same bank parity) whose generation equals ``header_generation``: what a
    token absent from the calls in between leaves behind. A reader that derives the generation from the epoch accepts
    its data records once a new header lands; the header-generation reader does not."""

    return packet_records(rows_old, epoch - 4, header_generation)


# ------------------------------------------------------------------------------------------------- B evolution
B_SEQUENCES = ((2, 40, 5, 64, 2), (8, 2, 2, 8), (64, 16, 16, 64))


def evolution(sequence: tuple[int, ...], max_requests: int, seed: int) -> list[list[int]]:
    """Request ids of the slots per step: each step keeps a random subset of the previous step's requests (in their
    order, then new ones), so requests leave, stay and enter; ids are unique per step and below ``max_requests``."""

    g = torch.Generator().manual_seed(seed)
    live: list[int] = []
    free = list(range(max_requests))
    steps = []
    for b in sequence:
        keep = min(len(live), int(torch.randint(0, b + 1, (1,), generator=g)))
        perm = torch.randperm(len(live), generator=g)[:keep].sort().values.tolist()
        kept = [live[i] for i in perm]
        for rid in live:
            if rid not in kept:
                free.append(rid)
        new = []
        while len(kept) + len(new) < b:
            new.append(free.pop(int(torch.randint(0, len(free), (1,), generator=g))))
        live = kept + new
        steps.append(list(live))
    return steps


# ------------------------------------------------------------------------------------------------- arena checks
def changed_slots(before: torch.Tensor, after: torch.Tensor) -> set[int]:
    """Slots (first dim) of a pool whose bytes differ (bit patterns: a NaN a step leaves alone is unchanged)."""

    diff = (before.contiguous().view(torch.uint8) != after.contiguous().view(torch.uint8)).reshape(
        before.shape[0], -1).any(1)
    return set(torch.nonzero(diff).flatten().tolist())


def page_guard_failures(before: torch.Tensor, after: torch.Tensor, allowed: set[int]) -> set[int]:
    """Slots changed outside ``allowed`` (the call's completed blocks)."""

    return changed_slots(before, after) - allowed
