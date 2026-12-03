"""Golden of the multi-request TP7 attention layer (ranks 1..7) and the record formats its single-layer checks read.

The golden of a call starts from the layer's inputs (the rows x and residual, the rank's weights, the paged K pool and
the block tables) and the block selection of every token (the selection the rank0 stand-in published, or the
kernel's records read back), and gives the attention rows:

* the query rows of the rank's heads and the step's K rows (``attention_inputs``): the MXFP8 image of
  ``Norm(x + r)``, the Q / K projections summed in FP64 and rounded to BF16, Gemma RMSNorm, RoPE, E4M3 (the
  single-request reference's arithmetic, ``ia_moe_q8_dcp8_reference.attention_inputs``, over N tokens at once);
* the keys of every token (``selected_keys``): the selected blocks' rows gathered from the pool through the block
  table, the step's own rows from the golden K rows, causal per token (position <= past + j) inside the selected
  blocks only; laid out in the selection records' owner-major order, 128 keys per tile of eight blocks;
* exact softmax (``exact_heads``): FP64 scores, softmax and P V without any quantization of P or O;
* the output projection (``project``) in two forms:
    - ``staged`` (the gate): the head outputs in BF16, their MXFP8 image (the O image the output projection consumes),
      the product with the rank's Wo in FP64 rounded to BF16 (the reduce-scatter record), the seven ranks' records
      summed in FP32 in rank order and rounded to BF16 -- the single-request stack's exact-softmax golden with its
      softmax in FP64 (``ia_moe_q8_dcp8_reference.attention_partial``, the exact form);
    - ``pure``: the FP64 head outputs times the dequantized Wo in FP64, summed in FP64 (report);
* the hard gate on every request's eight attention rows (relative L2 to the ``staged`` form; ``gate_mode``): the
  absolute ``ATTN_MAX_REL`` (3%) on the service distribution (K history E4M3(randn x 1.0) as in
  test_ia_moe_q8_dcp8_tp8, the real top-k selection, every history length); on the stress distributions (another K
  scale, other selection shapes) max(3%, 1.1 x the item floor), the floor being the same request's distance of the
  item-numerics emulation (``emulate_items``) to the golden, with the requests beyond 3% reported. The distance to the
  ``pure`` form is reported only. The item numerics themselves (E4M3 P, the tile outputs, the MXFP8 O image) sit at
  2.4-2.7% of this golden with K x 1.0 and 3.2-3.7% with K x 0.2 (CPU, 4K tier, flat softmax), under 1% when the
  softmax is peaked.

Parameterization by the kernel's policy (``Policy``: arm, item segments G, PROJ tail K splits, OPROJ token group, the
item arithmetic ``item_form``): the
exact softmax does not depend on it; ``exact_segments`` gives the exact FP64 partial (output, log-sum-exp) of every
segment of the item partition (T arm: tiles of eight entries of the owner-major list, segment g = tiles
[16 g / G, 16 (g + 1) / G)), whose merge is the exact output, and ``emulate_items`` the item numerics (FP32 scores,
E4M3 P, FP32 tile outputs, the FP32 in-order log-sum-exp merge, BF16 segment outputs merged in segment order), a
report that localizes a failure of the gate. The PROJ tail K splits change only the kernel's Q rounding, which the
golden computes exactly; they are recorded, not modelled.

Also here: the rank0 stand-in's selection shapes and record encoder, the decoders of the selection records, the
all-gather (AG) records of the attention rows and the reduce-scatter (RS) records, and the snapshot / check of the
arena header words (counter lines and per-CTA epoch / use-count words). Nothing here calls a kernel under test.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass, field

import torch

from tests.inference.high_tps.msa_v2 import ia_moe_q8_dcp8_reference as ref
from tests.inference.high_tps.msa_v2.tp7_batch_reference import ATTN_MAX_REL, rel_l2_requests

TOKENS = 8
BLOCK_TOKENS = 16
PAGE_BLOCKS = 32
PAGE_TOKENS = PAGE_BLOCKS * BLOCK_TOKENS
TOP_K = 128
WORLD = 8
GRID = 148
HIDDEN = 7168
HEAD_DIM = 256
VALUE_DIM = 192
ROPE_DIMS = HEAD_DIM - VALUE_DIM  # V = K[64:256]
MAIN_HEADS = 16
TAIL_MAX_HEADS = 4
SOFTMAX_SCALE = 1.0 / 16.0  # 1 / sqrt(256)
SOFTMAX_C = float(torch.tensor(0.0625 * 1.4426950408889634, dtype=torch.float32))  # RN(scale x log2 e)
TILE_BLOCKS = 8  # entries of the owner-major list per item tile (128 keys)
TILE_KEYS = TILE_BLOCKS * BLOCK_TOKENS
TOKEN_TILES = TOP_K // TILE_BLOCKS  # 16
SEL_REC_PER_TOKEN = 23
SEL_REC_SLOTS = 6
OWNER_ROWS = HIDDEN // WORLD  # 896 rows of the attention row per owner rank
OWNER_CHUNKS = OWNER_ROWS // 64  # 14
RS_REC_ELEMS = 6
RS_REC_PER_CHUNK = -(-64 // RS_REC_ELEMS)  # 11
AG_REC_PER_GROUP = 6
OWNER_GROUPS = OWNER_ROWS // 32  # 28
AG_REC_PER_TOKEN = OWNER_GROUPS * AG_REC_PER_GROUP  # 168

# Arena header (ia_m3_abi.h, frozen): counter sets, per-CTA epoch and use-count words.
COUNTER_LINE_BYTES = 128
COUNTER_LINE_WORDS = COUNTER_LINE_BYTES // 4
COUNTER_LINES = 96
COUNTER_SET_BYTES = COUNTER_LINES * COUNTER_LINE_BYTES
MAX_B = 64
EPOCH_ATTN_OFF = MAX_B * COUNTER_SET_BYTES
EPOCH_WORDS_BYTES = 1024
EPOCH_B_OFF = EPOCH_ATTN_OFF + EPOCH_WORDS_BYTES
HEADER_WORDS_BYTES = EPOCH_B_OFF + MAX_B * EPOCH_WORDS_BYTES  # counters + epoch + use counts
MOE_COUNTER_SET_BYTES = 128 * COUNTER_LINE_BYTES  # moe_m3_abi.h: 128 lines per set
MOE_EPOCH_OFF = MAX_B * MOE_COUNTER_SET_BYTES
MOE_EPOCH_B_OFF = MOE_EPOCH_OFF + EPOCH_WORDS_BYTES
# Counter lines of the attention kernel (ia_m3_abi.h).
CNT_ITEM_TICKET = 39
CNT_PROJ_UNIT = 54  # 54 .. 57: one line per 128-token pass, word = head
CNT_O_IMAGE = 58  # word = token group
CNT_OPROJ_PAIR = 59  # word = token group
CNT_RESERVED = 60  # 60 .. 63
CNT_X_READY = 64  # 64 .. 67
CNT_PV_IN = 68  # 68 .. 83, word = token % 32
# Record regions of the IA arena (ia_m3_abi.h, frozen; static_assert there: kInbox2, kSelRec).
INBOX1_TOKEN_BYTES = 2 * WORLD * OWNER_CHUNKS * RS_REC_PER_CHUNK * 16  # [bank][src][chunk][11] records
INBOX2_TOKEN_BYTES = 2 * WORLD * AG_REC_PER_TOKEN * 16  # [bank][owner][168] records
INBOX2_OFF = 84291584
INBOX1_OFF = INBOX2_OFF - INBOX1_TOKEN_BYTES * 512  # the region before inbox2, page aligned
SEL_REC_OFF = 336998400
SEL_REC_TOKEN_BYTES = SEL_REC_PER_TOKEN * 16
# Control page words (slot_layout.h, frozen).
CTRL_PANEL_BARRIER = 0
CTRL_PUB_TICKET = 32
CTRL_ACK = 3200


def ceil_div(a: int, b: int) -> int:
    return -(-a // b)


# ============================================================================================ policy
def item_segments(n_tokens: int) -> int:
    """G(N) of ia_tp7m_policy.h: the largest G in {8, 4, 2, 1} with N G <= 148 (else 1)."""

    for g in (8, 4, 2):
        if n_tokens * g <= GRID:
            return g
    return 1


# "segment_bf16" rounds the normalized segment output before the FP32 merge.
# "fp32" keeps it in FP32; "bf16" also rounds the individual tile outputs.
ITEM_FORMS = ("fp32", "segment_bf16", "bf16")


@dataclass(frozen=True)
class Policy:
    """The numerics-relevant policy values of a call (ia_tp7m_policy.h policy_dump)."""

    n_tokens: int
    arm: str = "T"
    segments: int = 1
    tail_ksplits: int = 14
    oproj_group_tokens: int = 128
    item_form: str = "segment_bf16"  # the item arithmetic of the emulation (ITEM_FORMS)

    def __post_init__(self) -> None:
        if self.arm != "T":
            raise ValueError(f"item arm {self.arm!r}: only the T arm has a partition here")
        if self.segments not in (1, 2, 4, 8) or self.tail_ksplits not in (2, 7, 14) or self.oproj_group_tokens % 16:
            raise ValueError(f"policy outside the allowed sets: {self}")
        if self.item_form not in ITEM_FORMS:
            raise ValueError(f"item form {self.item_form!r}")


def policy_for(n_tokens: int, item_form: str = "segment_bf16") -> Policy:
    """The default policy table (ia_tp7m_policy.h) at N, the emulation in ``item_form``."""

    return Policy(n_tokens=n_tokens, segments=item_segments(n_tokens), item_form=item_form)


def policy_from_dump(dump, item_form: str = "segment_bf16") -> Policy:
    """A Policy from the kernel's policy_dump(N): a mapping with the PolicyDump field names n_tokens, item_segments,
    proj_tail_ksplits and oproj_group_tokens; the emulation in ``item_form``."""

    d = dict(dump)
    return Policy(n_tokens=int(d["n_tokens"]), segments=int(d["item_segments"]),
                  tail_ksplits=int(d["proj_tail_ksplits"]), oproj_group_tokens=int(d["oproj_group_tokens"]),
                  item_form=item_form)


def segment_tiles(g: int, segments: int, ntiles: int) -> tuple[int, int]:
    """Tile range [t0, t1) of segment g (T arm: 16 / G tiles per segment, item_ref.h seg_range)."""

    per = TOKEN_TILES // segments
    return min(g * per, ntiles), min((g + 1) * per, ntiles)


# ============================================================================================ selections
def row_blocks(past: int, t: int) -> int:
    """Blocks visible to row t of a request with ``past`` committed rows (its own block and every one before)."""

    return (past + t + BLOCK_TOKENS) // BLOCK_TOKENS


def selection_count(past: int, t: int) -> int:
    return min(TOP_K, row_blocks(past, t))


SHAPES = ("topk", "uniform", "clustered", "overlap", "disjoint")


def _forced(visible: int, force_begin: int, force_end: int) -> tuple[list[int], int, int]:
    nb, ne, _ = ref.force_plan(visible, force_begin, force_end)
    return list(range(nb)) + list(range(ne, visible)), nb, ne


def _fill(pick: list[int], need: int, lo: int, span: int, rng: random.Random) -> list[int]:
    """``pick`` without repeats, filled with fresh draws from [lo, lo + span) up to ``need`` blocks (list order)."""

    out, seen = [], set()
    for v in pick:
        if v not in seen:
            seen.add(v)
            out.append(v)
    while len(out) < need:
        v = lo + rng.randrange(span)
        if v not in seen:
            seen.add(v)
            out.append(v)
    return out[:need]


def make_selections(pasts: Sequence[int], shape: str = "topk", seed: int = 0, force_begin: int = 1,
                    force_end: int = 9) -> list[torch.Tensor]:
    """Block selection of every token of a call, in list order (unsorted, int64): a token that sees at most 128 blocks
    selects every visible block; else the forced window (the first ``force_begin`` and the last ``force_end`` visible
    blocks, the local block among them) plus ``128 - forced`` history blocks drawn after ``shape``:

    topk / uniform  a uniform sample of the free blocks (``topk`` shuffles the forced and the drawn blocks together);
    clustered       about 97% of a per-request base set, the rest fresh (the request's tokens overlap, u ~ 1.2);
    overlap         half of the previous token's draw, the rest fresh;
    disjoint        token j of a request draws from a disjoint stretch of a per-request permutation.
    Deterministic in (pasts, shape, seed); every rank derives the same lists."""

    if shape not in SHAPES:
        raise ValueError(f"shape must be one of {SHAPES}")
    out: list[torch.Tensor] = []
    for b, past in enumerate(pasts):
        rng = random.Random(seed * 1_000_003 + b * 7919 + SHAPES.index(shape))
        base: list[int] | None = None
        perm: list[int] | None = None
        prev: list[int] = []
        for j in range(TOKENS):
            visible = row_blocks(past, j)
            if visible <= TOP_K:
                ids = list(range(visible))
                rng.shuffle(ids)
                out.append(torch.tensor(ids, dtype=torch.long))
                prev = ids
                continue
            forced, nb, ne = _forced(visible, force_begin, force_end)
            need = TOP_K - len(forced)
            span = ne - nb  # the free history blocks [nb, ne)
            if shape in ("topk", "uniform"):
                drawn = [nb + v for v in rng.sample(range(span), need)]
            elif shape == "clustered":
                if base is None:  # the request's base set, from its first long row's free blocks
                    base = sorted(nb + v for v in rng.sample(range(span), min(need, span)))
                pick = [v for v in base if v < ne and rng.randrange(32) != 0][:need]
                drawn = _fill(pick, need, nb, span, rng)
            elif shape == "overlap":
                drawn = _fill([v for v in prev if nb <= v < ne][: need // 2], need, nb, span, rng)
            else:  # disjoint: token j takes a disjoint stretch of the request's permutation
                if perm is None:
                    perm = list(range(nb, ne))
                    rng.shuffle(perm)
                drawn = _fill([perm[(j * need + i) % len(perm)] for i in range(min(need, len(perm)))], need, nb,
                              span, rng)
            prev = drawn
            ids = forced + drawn
            rng.shuffle(ids)
            out.append(torch.tensor(ids, dtype=torch.long))
    return out


def check_selections(lists: Sequence[torch.Tensor], pasts: Sequence[int], force_begin: int = 1,
                     force_end: int = 9) -> list[str]:
    """What the attention kernel may assume of a selection (the index kernel's output format): token t selects
    selection_count distinct visible blocks, its local block among them, and the forced window when it sees more than
    128 blocks."""

    errors = []
    for tok, ids in enumerate(lists):
        past, j = pasts[tok // TOKENS], tok % TOKENS
        visible = row_blocks(past, j)
        s = set(int(v) for v in ids.tolist())
        if len(s) != ids.numel() or ids.numel() != selection_count(past, j):
            errors.append(f"token {tok}: {ids.numel()} entries ({len(s)} distinct), expected {selection_count(past, j)}")
        if any(v < 0 or v >= visible for v in s):
            errors.append(f"token {tok}: a block outside [0, {visible})")
        if visible - 1 not in s:
            errors.append(f"token {tok}: the local block {visible - 1} is not selected")
        if visible > TOP_K and not set(_forced(visible, force_begin, force_end)[0]) <= s:
            errors.append(f"token {tok}: the forced window is not selected")
    return errors


def owner_major(ids: torch.Tensor) -> torch.Tensor:
    """The selection records' order of a token's blocks: ascending (owner = id % 8, slot = id / 8)."""

    ids = ids.long()
    key = (ids % WORLD) * (1 << 40) + ids // WORLD
    return ids[torch.argsort(key)]


# ============================================================================================ selection records
def encode_selection_records(lists: Sequence[torch.Tensor], pasts: Sequence[int]) -> torch.Tensor:
    """Words 0..2 of every token's 23 selection records (int32 [N, 23, 3]; ia_m3_abi.h "Selection records"; word 3 is
    the publication tag, the stand-in's): record 0 = owner counts 0..3 / 4..7 (a byte each), count | blocks << 8
    (blocks = the row's visible blocks); records 1..22 = six u16 entries (slot = id / 8) in owner-major order."""

    n = len(lists)
    out = torch.zeros((n, SEL_REC_PER_TOKEN, 3), dtype=torch.int64)
    for tok, ids in enumerate(lists):
        past, j = pasts[tok // TOKENS], tok % TOKENS
        om = owner_major(ids)
        counts = torch.bincount(om % WORLD, minlength=WORLD).tolist()
        out[tok, 0, 0] = sum(counts[r] << (8 * r) for r in range(4))
        out[tok, 0, 1] = sum(counts[4 + r] << (8 * r) for r in range(4))
        out[tok, 0, 2] = om.numel() | (row_blocks(past, j) << 8)
        slots = torch.zeros((SEL_REC_PER_TOKEN - 1) * SEL_REC_SLOTS, dtype=torch.int64)
        slots[:om.numel()] = om // WORLD
        pairs = slots.view(SEL_REC_PER_TOKEN - 1, 3, 2)
        out[tok, 1:] = pairs[..., 0] | (pairs[..., 1] << 16)
    return torch.where(out >= 2 ** 31, out - 2 ** 32, out).to(torch.int32)


@dataclass
class SelectionRow:
    ids: torch.Tensor  # owner-major block ids
    count: int
    blocks: int


def decode_selection_records(words: torch.Tensor) -> list[SelectionRow]:
    """The owner-major selection of every token from its records (int32 [N, 23, >= 3] words)."""

    w = words[..., :3].to("cpu", torch.int64) & 0xFFFFFFFF
    out = []
    for tok in range(w.shape[0]):
        counts = [int((w[tok, 0, r // 4] >> (8 * (r % 4))) & 0xFF) for r in range(WORLD)]
        count, blocks = int(w[tok, 0, 2] & 0xFF), int(w[tok, 0, 2] >> 8)
        if sum(counts) != count:
            raise ValueError(f"token {tok}: owner counts sum to {sum(counts)}, the record says {count}")
        flat = w[tok, 1:].reshape(-1)
        slots = torch.stack([flat & 0xFFFF, flat >> 16], -1).reshape(-1)[:count]
        owners = torch.repeat_interleave(torch.arange(WORLD), torch.tensor(counts))
        out.append(SelectionRow(slots * WORLD + owners, count, blocks))
    return out


# ============================================================================================ AG / RS records
def decode_ag_rows(inbox2: torch.Tensor, epoch: int, n_tokens: int) -> tuple[torch.Tensor, int]:
    """The attention rows a rank received (BF16 [N, 7168]) from its inbox2 region (uint8 view of [kNCap][2 banks][8
    owners][168 records][16 B]; bank epoch & 1): record 6 g + p of owner o holds elements o 896 + 32 g + 6 p .. + 5
    (p < 5) or .. + 1 (p = 5), word 3 the tag. Returns (rows, records whose tag differs from ``epoch``)."""

    rec = inbox2[: n_tokens * 2 * WORLD * AG_REC_PER_TOKEN * 16].view(torch.int32).view(
        n_tokens, 2, WORLD, AG_REC_PER_TOKEN, 4)[:, epoch & 1]
    bad = int((rec[..., 3] != _i32(epoch)).sum())
    halves = rec[..., :3].contiguous().view(torch.int16).view(n_tokens, WORLD, OWNER_GROUPS, AG_REC_PER_GROUP, 6)
    groups = halves.reshape(n_tokens, WORLD, OWNER_GROUPS, AG_REC_PER_GROUP * 6)[..., :32]
    return groups.reshape(n_tokens, HIDDEN).view(torch.bfloat16), bad


def decode_rs_slice(inbox1: torch.Tensor, epoch: int, src: int, n_tokens: int) -> tuple[torch.Tensor, int]:
    """Source ``src``'s reduce-scatter partial of the owner's 896 rows (BF16 [N, 896]) from the owner's inbox1 region
    (uint8 view of [kNCap][2 banks][8 src][14 chunks][11 records][16 B]; six rows per record, word 3 the tag)."""

    rec = inbox1[: n_tokens * 2 * WORLD * OWNER_CHUNKS * RS_REC_PER_CHUNK * 16].view(torch.int32).view(
        n_tokens, 2, WORLD, OWNER_CHUNKS, RS_REC_PER_CHUNK, 4)[:, epoch & 1, src]
    bad = int((rec[..., 3] != _i32(epoch)).sum())
    rows = rec[..., :3].contiguous().view(torch.int16).reshape(n_tokens, OWNER_CHUNKS, RS_REC_PER_CHUNK * 6)[..., :64]
    return rows.reshape(n_tokens, OWNER_ROWS).view(torch.bfloat16), bad


def encode_rs_records(part: torch.Tensor, epoch: int) -> torch.Tensor:
    """int32 [N, 14, 11, 4]: one source's reduce-scatter records of an owner's 896 rows (BF16 [N, 896]; six rows per
    record, the last record of a chunk four, tag ``epoch``), the layout ``decode_rs_slice`` reads."""

    n = part.shape[0]
    rows = torch.zeros((n, OWNER_CHUNKS, RS_REC_PER_CHUNK * RS_REC_ELEMS), dtype=torch.int16)
    rows[..., :64] = part.contiguous().view(torch.int16).view(n, OWNER_CHUNKS, 64)
    out = torch.zeros((n, OWNER_CHUNKS, RS_REC_PER_CHUNK, 4), dtype=torch.int32)
    out[..., :3] = rows.view(n, OWNER_CHUNKS, RS_REC_PER_CHUNK, RS_REC_ELEMS).contiguous().view(torch.int32)
    out[..., 3] = _i32(epoch)
    return out


def encode_ag_records(rows: torch.Tensor, epoch: int) -> torch.Tensor:
    """int32 [N, 8, 168, 4]: the eight owners' all-gather records of attention rows (BF16 [N, 7168]; record 6 g + p of
    owner o = elements o 896 + 32 g + 6 p .., zero halfs past the group's 32, tag ``epoch``)."""

    n = rows.shape[0]
    g = torch.zeros((n, WORLD, OWNER_GROUPS, AG_REC_PER_GROUP * 6), dtype=torch.int16)
    g[..., :32] = rows.contiguous().view(torch.int16).view(n, WORLD, OWNER_GROUPS, 32)
    out = torch.zeros((n, WORLD, AG_REC_PER_TOKEN, 4), dtype=torch.int32)
    out[..., :3] = g.view(n, WORLD, AG_REC_PER_TOKEN, 6).contiguous().view(torch.int32)
    out[..., 3] = _i32(epoch)
    return out


def _i32(v: int) -> int:
    v &= 0xFFFFFFFF
    return v - (1 << 32) if v >= 1 << 31 else v


# ============================================================================================ arena header words
@dataclass
class HeaderWords:
    """Counter sets [64][96 lines][32 words], per-CTA epochs [148] and use counts [64][148] of one IA arena (u32 as
    int64), with the MoE arena's epoch / use-count words of the same slot when given."""

    counters: torch.Tensor
    epoch: torch.Tensor
    use: torch.Tensor
    moe_epoch: torch.Tensor | None = None
    moe_use: torch.Tensor | None = None


def header_words(ia_header: torch.Tensor, moe_header: torch.Tensor | None = None) -> HeaderWords:
    """Snapshot of the header words (``ia_header``: uint8 view of the arena's first HEADER_WORDS_BYTES; ``moe_header``:
    uint8 view of the MoE arena's first MOE_EPOCH_B_OFF + 64 KB)."""

    w = ia_header[:HEADER_WORDS_BYTES].view(torch.int32).to("cpu", torch.int64) & 0xFFFFFFFF
    counters = w[: EPOCH_ATTN_OFF // 4].view(MAX_B, COUNTER_LINES, COUNTER_LINE_WORDS)
    epoch = w[EPOCH_ATTN_OFF // 4: EPOCH_ATTN_OFF // 4 + GRID]
    use = w[EPOCH_B_OFF // 4:].view(MAX_B, EPOCH_WORDS_BYTES // 4)[:, :GRID]
    hw = HeaderWords(counters.clone(), epoch.clone(), use.clone())
    if moe_header is not None:
        m = moe_header[: MOE_EPOCH_B_OFF + MAX_B * EPOCH_WORDS_BYTES].view(torch.int32).to("cpu", torch.int64)
        m = m & 0xFFFFFFFF
        hw.moe_epoch = m[MOE_EPOCH_OFF // 4: MOE_EPOCH_OFF // 4 + GRID].clone()
        hw.moe_use = m[MOE_EPOCH_B_OFF // 4:].view(MAX_B, EPOCH_WORDS_BYTES // 4)[:, :GRID].clone()
    return hw


@dataclass
class CounterReport:
    failures: list[str] = field(default_factory=list)
    delta: torch.Tensor | None = None  # set B's per-call delta [96][32]
    model_mismatch: list[str] = field(default_factory=list)  # lines off the ABI arrival model (report)


def check_header(before: HeaderWords, after: HeaderWords, n_requests: int, label: str) -> CounterReport:
    """The words of one receive call of B requests: every CTA's epoch +1 and its use count of B +1 (the other counts
    unchanged, every CTA alike); the MoE arena's words equal the main arena's (when given); no counter set but B's
    changed; every word of set B equal to (its delta in this call) x (B's use count): the per-call arrivals depend on
    the shape alone and the counters started from zero."""

    rep = CounterReport()
    b = n_requests - 1
    de = after.epoch - before.epoch
    if not bool((de == 1).all()):
        rep.failures.append(f"{label}: epoch advance per CTA {sorted(set(de.tolist()))[:4]}, expected 1")
    if not bool((after.epoch == after.epoch[0]).all()):
        rep.failures.append(f"{label}: the CTAs' epochs differ")
    du = after.use - before.use
    want = torch.zeros_like(du)
    want[b] = 1
    if not torch.equal(du, want):
        rows = (du != want).any(1).nonzero().flatten().tolist()
        rep.failures.append(f"{label}: use counts of B = {[r + 1 for r in rows][:6]} advanced unlike one call of B = "
                            f"{n_requests}")
    if after.moe_epoch is not None:
        if not torch.equal(after.moe_epoch, after.epoch) or not torch.equal(after.moe_use[b], after.use[b]):
            rep.failures.append(f"{label}: the MoE arena's epoch / use-count words differ from the main arena's")
    dc = after.counters - before.counters
    other = dc.clone()
    other[b] = 0
    if bool(other.any()):
        sets = (other != 0).flatten(1).any(1).nonzero().flatten().tolist()
        rep.failures.append(f"{label}: counter sets of B = {[s + 1 for s in sets][:6]} changed in a call of B = "
                            f"{n_requests}")
    u = int(after.use[b, 0])
    rep.delta = dc[b]
    if not torch.equal(after.counters[b], (dc[b] * u) & 0xFFFFFFFF):
        bad = (after.counters[b] != (dc[b] * u) & 0xFFFFFFFF).nonzero().tolist()
        rep.failures.append(f"{label}: set B = {n_requests} lines (line, word) {bad[:6]} != per-call delta x use "
                            f"count {u}")
    return rep


def counter_model(n_tokens: int, policy: Policy, arena: str, tail_heads: int = 3) -> dict[tuple[int, int], int]:
    """Per-call arrivals of set B on the attention ranks from the frozen ABI's formulas (ia_m3_abi.h): (line, word) ->
    count; every other word of the set 0. ``arena``: main or tail. Lines whose arena split the ABI leaves to the kernel
    (O image, segments, pair) are modelled on the main arena; a mismatch is reported, not gated."""

    out: dict[tuple[int, int], int] = {}
    passes = ceil_div(n_tokens, 128)
    if arena == "main":
        out[(CNT_ITEM_TICKET, 0)] = max(n_tokens * policy.segments, GRID)
        for r in range(4):
            out[(CNT_X_READY + r, 0)] = 2 * n_tokens
        for p in range(passes):
            for h in range(MAIN_HEADS + 1):
                out[(CNT_PROJ_UNIT + p, h)] = 2 * 4
        groups = ceil_div(n_tokens, policy.oproj_group_tokens)
        for g in range(groups):
            out[(CNT_O_IMAGE, g)] = min(policy.oproj_group_tokens, n_tokens - g * policy.oproj_group_tokens)
            out[(CNT_OPROJ_PAIR, g)] = HIDDEN // 128
        for t in range(n_tokens):  # pv_in_arrivals(G): one per segment, G = 1 included
            out[(CNT_PV_IN + t // 32, t % 32)] = policy.segments
    else:
        for p in range(passes):
            for h in range(tail_heads):
                out[(CNT_PROJ_UNIT + p, h)] = 2 * policy.tail_ksplits
    return out


def model_mismatch(delta: torch.Tensor, model: dict[tuple[int, int], int], label: str) -> list[str]:
    """The counter lines whose per-call delta differs from the model, one entry per line: the words that differ and
    their (delta, model) pairs (lines 60..63, kCntReserved, are not modelled)."""

    want = torch.zeros_like(delta)
    for (line, word), v in model.items():
        want[line, word] = v
    d, w = delta.clone(), want.clone()
    d[CNT_RESERVED:CNT_RESERVED + 4] = 0
    w[CNT_RESERVED:CNT_RESERVED + 4] = 0
    out = []
    for ln in (d != w).any(1).nonzero().flatten().tolist():
        words = (d[ln] != w[ln]).nonzero().flatten().tolist()
        pairs = sorted({(int(delta[ln, x]), int(want[ln, x])) for x in words})
        out.append(f"{label}: line {ln}: {len(words)} words (first {words[0]}) delta / ABI model {pairs[:4]}")
    return out


# ============================================================================================ golden: inputs
def attention_inputs(w: dict, heads: int, x_in: torch.Tensor, r_in: torch.Tensor, positions: torch.Tensor,
                     rope: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """E4M3 query rows of the rank's heads (FP64 values [N, heads, 256]) and the step's E4M3 K rows (FP64 [N, 256]) of
    the call's N rows (``positions`` int64 [N]): the single-request reference's arithmetic over N rows."""

    n = x_in.shape[0]
    xq = ref.mx_image_values(ref.gemma_norm(x_in.float() + r_in.float(), w["input_gamma"]))
    q = ref.bf16_round(ref.dot64(xq, ref.mx_dequant(w["wq"][: heads * HEAD_DIM], w["wq_scales"][: heads * HEAD_DIM])))
    k = ref.bf16_round(ref.dot64(xq, ref.mx_dequant(w["wk"], w["wk_scales"])))
    cs = rope[positions.long()]
    cos, sin = cs[:, : ref.ROPE_HALF], cs[:, ref.ROPE_HALF: 2 * ref.ROPE_HALF]
    qn = ref.rope_rows(ref.gemma_norm(q.view(n, heads, HEAD_DIM), w["q_gamma"]), cos[:, None], sin[:, None])
    kn = ref.rope_rows(ref.gemma_norm(k, w["k_gamma"]), cos, sin)
    return (qn.to(torch.float8_e4m3fn).double(), kn.to(torch.float8_e4m3fn).double())


@dataclass
class TokenKeys:
    """The keys of one request's eight tokens in tile layout: keys / values FP64 [8, 2048, 256], valid [8, 2048]
    (entry e of the token's owner-major list at keys [16 e, 16 e + 16)), entries [8]."""

    keys: torch.Tensor
    valid: torch.Tensor
    entries: list[int]


def selected_keys(pool_k: torch.Tensor, table: torch.Tensor, rid: int, past: int, step_k: torch.Tensor,
                  lists: Sequence[torch.Tensor]) -> TokenKeys:
    """Request ``rid``'s keys of its eight tokens: the selected blocks' rows from the pool (uint8 [512 S, 1, 256])
    through block-table row ``rid`` for positions below past, the step's golden rows ``step_k`` (FP64 [8, 256]) for
    positions past .. past + 7; position <= past + j valid for token j."""

    dev = pool_k.device
    flat = pool_k.reshape(-1, HEAD_DIM)
    ids = torch.full((TOKENS, TOP_K), -1, dtype=torch.long)
    entries = []
    for j, sel in enumerate(lists):
        om = owner_major(sel)
        ids[j, : om.numel()] = om
        entries.append(int(om.numel()))
    ids = ids.to(dev)
    pos = ids[:, :, None] * BLOCK_TOKENS + torch.arange(BLOCK_TOKENS, device=dev)  # [8, 128, 16]
    qpos = past + torch.arange(TOKENS, device=dev)
    valid = (ids[:, :, None] >= 0) & (pos <= qpos[:, None, None])
    pos = torch.where(valid, pos, torch.zeros_like(pos))
    trow = table.to(dev)[rid].long()
    page = trow[pos // PAGE_TOKENS]
    rows = (page * PAGE_BLOCKS + (pos // BLOCK_TOKENS) % PAGE_BLOCKS) * BLOCK_TOKENS + pos % BLOCK_TOKENS
    hist = valid & (pos < past)
    keys = torch.zeros((TOKENS, TOP_K, BLOCK_TOKENS, HEAD_DIM), dtype=torch.float64, device=dev)
    keys[hist] = flat[rows[hist]].view(torch.float8_e4m3fn).double()
    new = valid & (pos >= past)
    keys[new] = step_k.to(dev)[pos[new] - past]
    return TokenKeys(keys.view(TOKENS, TOP_K * BLOCK_TOKENS, HEAD_DIM),
                     valid.view(TOKENS, TOP_K * BLOCK_TOKENS), entries)


# ============================================================================================ golden: softmax
def exact_heads(q: torch.Tensor, tk: TokenKeys) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact softmax of one request: q FP64 [8, heads, 256] -> (outputs FP64 [8, heads, 192], natural log-sum-exp
    of the scaled scores FP64 [8, heads])."""

    s = torch.einsum("thd,tkd->thk", q, tk.keys) * SOFTMAX_SCALE
    s = s.masked_fill(~tk.valid[:, None, :], -math.inf)
    lse = torch.logsumexp(s, -1)
    p = torch.exp(s - lse[..., None])
    return torch.einsum("thk,tkv->thv", p, tk.keys[..., ROPE_DIMS:]), lse


def exact_segments(q: torch.Tensor, tk: TokenKeys, segments: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The exact partials of the item segments (T arm): (outputs FP64 [G, 8, heads, 192], log-sum-exp FP64
    [G, 8, heads]; an empty segment: output 0, lse -inf)."""

    s = torch.einsum("thd,tkd->thk", q, tk.keys) * SOFTMAX_SCALE
    s = s.masked_fill(~tk.valid[:, None, :], -math.inf)
    outs, lses = [], []
    for g in range(segments):
        k0, k1 = g * (TOKEN_TILES // segments) * TILE_KEYS, (g + 1) * (TOKEN_TILES // segments) * TILE_KEYS
        sg = s[..., k0:k1]
        lse = torch.logsumexp(sg, -1)
        p = torch.where(torch.isfinite(lse)[..., None], torch.exp(sg - lse[..., None]), torch.zeros_like(sg))
        p = torch.nan_to_num(p, nan=0.0)
        outs.append(torch.einsum("thk,tkv->thv", p, tk.keys[:, k0:k1, ROPE_DIMS:]))
        lses.append(lse)
    return torch.stack(outs), torch.stack(lses)


def merge_exact(outs: torch.Tensor, lses: torch.Tensor) -> torch.Tensor:
    """The exact merge of segment partials: sum_g exp(lse_g - LSE) o_g."""

    total = torch.logsumexp(lses, 0)
    w = torch.exp(lses - total).nan_to_num(nan=0.0)
    return (w[..., None] * outs).sum(0)


# ============================================================================================ emulation (report)
def _merge_step(M: torch.Tensor, W: torch.Tensor, lse: torch.Tensor):
    """item_ref.h merge_step over tensors (FP32): returns (M, W, a, b) for acc = fma(b, O, RN(acc a))."""

    dead = lse == -math.inf
    first = ~dead & (M == -math.inf)
    mn = torch.maximum(M, lse)
    a = torch.where(M == mn, torch.ones_like(M), torch.exp2((M - mn).double()).float())
    b = torch.where(lse == mn, torch.ones_like(M), torch.exp2((lse - mn).double()).float())
    w_new = ((W * a).float() + b).float()
    a = torch.where(dead, torch.ones_like(a), torch.where(first, torch.zeros_like(a), a))
    b = torch.where(dead, torch.zeros_like(b), torch.where(first, torch.ones_like(b), b))
    W = torch.where(dead, W, torch.where(first, torch.ones_like(W), w_new))
    M = torch.where(dead, M, torch.where(first, lse, mn))
    return M, W, a, b


def _fma(b: torch.Tensor, o: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    return (b.double() * o.double() + c.double()).float()


def emulate_items(q: torch.Tensor, tk: TokenKeys, segments: int, form: str = "segment_bf16") -> torch.Tensor:
    """The item numerics of the T arm (item_ref.h ``reference``) of one request: BF16-valued FP32 outputs
    [8, heads, 192]. Per tile of 128 keys: S as FP32, m the valid maximum, mc = RN(m c), p = 2^(RN(S c) - mc), l the
    exact sum of p, P = E4M3(p), O_s = FP32(P V) x RN(1 / l) when l >= 0.5, lse_s = RN(mc + log2 l); tiles merged
    in order inside a segment (FP32 state), the normalized segment output rounded to BF16 and FP32 lse RN(M + log2 W); segments
    merged in order the same way (G > 1); the token's output rounded to BF16 once. "bf16" also rounds tile O_s, and "fp32" omits the segment rounding."""

    t, h = q.shape[0], q.shape[1]
    c = torch.tensor(SOFTMAX_C, dtype=torch.float32, device=q.device)
    s = torch.einsum("thd,tkd->thk", q, tk.keys).float().view(t, h, TOKEN_TILES, TILE_KEYS)
    valid = tk.valid.view(t, 1, TOKEN_TILES, TILE_KEYS).expand(t, h, TOKEN_TILES, TILE_KEYS)
    v = tk.keys[..., ROPE_DIMS:].view(t, TOKEN_TILES, TILE_KEYS, VALUE_DIM)
    m = s.masked_fill(~valid, -math.inf).amax(-1)
    mc = (m * c).float()
    xc = (s * c).float()
    p = torch.where(valid, torch.exp2((xc - mc[..., None]).double()), torch.zeros_like(s, dtype=torch.float64))
    p = p.nan_to_num(nan=0.0)
    psum = p.sum(-1)
    pq = p.float().clamp(max=448.0).to(torch.float8_e4m3fn).double()
    pv = torch.einsum("thnk,tnkv->thnv", pq, v)
    live = psum >= 0.5
    inv = torch.where(live, (1.0 / psum).float(), torch.zeros_like(psum, dtype=torch.float32))
    lse_t = torch.where(live, (mc.double() + torch.log2(psum)).float(), torch.full_like(inv, -math.inf))
    o_t = (pv.float() * inv[..., None]).float()
    if form == "bf16":
        o_t = ref.bf16_round(o_t)
    seg_o, seg_lse = [], []
    per = TOKEN_TILES // segments
    for g in range(segments):
        M = torch.full((t, h), -math.inf, device=q.device)
        W = torch.zeros((t, h), device=q.device)
        acc = torch.zeros((t, h, VALUE_DIM), device=q.device)
        for ti in range(g * per, (g + 1) * per):
            M, W, a, b = _merge_step(M, W, lse_t[..., ti])
            prev = torch.zeros_like(acc) if ti == g * per else (acc * a[..., None]).float()
            acc = _fma(b[..., None], o_t[:, :, ti], prev)
        out = torch.where(W[..., None] > 0, (acc / W[..., None]).float(), torch.zeros_like(acc))
        seg_o.append(ref.bf16_round(out) if form in ("bf16", "segment_bf16") else out)
        seg_lse.append(torch.where(W > 0, (M.double() + torch.log2(W.double())).float(), torch.full_like(W, -math.inf)))
    if segments == 1:
        return ref.bf16_round(seg_o[0])
    M = torch.full((t, h), -math.inf, device=q.device)
    W = torch.zeros((t, h), device=q.device)
    acc = torch.zeros((t, h, VALUE_DIM), device=q.device)
    for g in range(segments):
        M, W, a, b = _merge_step(M, W, seg_lse[g])
        acc = torch.where((b == 0)[..., None], acc, _fma(b[..., None], seg_o[g], (acc * a[..., None]).float()))
    return ref.bf16_round(torch.where(W[..., None] > 0, (acc / W[..., None]).float(), torch.zeros_like(acc)))


# ============================================================================================ golden: projection
def project(o: torch.Tensor, w: dict, heads: int, form: str) -> torch.Tensor:
    """The rank's output-projection partial of head outputs o [N, heads, 192]: ``staged`` = BF16(MXFP8(BF16(o)) Wo^T)
    as FP32 (the reduce-scatter record); ``pure`` = o Wo^T in FP64."""

    n = o.shape[0]
    wo = ref.mx_dequant(w["wo"][:, : heads * VALUE_DIM].contiguous(), w["wo_scales"][:, : heads * VALUE_DIM // 32]
                        .contiguous())
    flat = o.reshape(n, heads * VALUE_DIM)
    if form == "staged":
        return ref.bf16_round(ref.dot64(ref.mx_image_values(ref.bf16_round(flat.float())), wo))
    if form == "pure":
        return flat.double() @ wo.double().T
    raise ValueError("form must be staged or pure")


@dataclass
class RankGolden:
    """This attention rank's partials of the call's attention rows and its step K rows."""

    staged: torch.Tensor  # FP32 BF16-valued [N, 7168]
    pure: torch.Tensor  # FP64 [N, 7168]
    emulated: torch.Tensor | None  # FP32 BF16-valued [N, 7168] (item numerics), or None
    step_k: torch.Tensor  # FP64 [N, 256] E4M3 values
    q: torch.Tensor  # FP64 [N, heads, 256] E4M3 values


def rank_golden(w: dict, heads: int, x_in: torch.Tensor, r_in: torch.Tensor, slots: Sequence[tuple[int, int]],
                pool_k: torch.Tensor, table: torch.Tensor, rope: torch.Tensor, lists: Sequence[torch.Tensor],
                policy: Policy | None = None) -> RankGolden:
    """The golden partials of this attention rank (``heads`` heads, plan tensors ``w`` sliced to them) for request
    slots ``(req_id, past)``; ``lists[t]`` token t's selected blocks; ``policy``: also the item-numerics emulation."""

    n = TOKENS * len(slots)
    pasts = torch.tensor([p for _, p in slots], dtype=torch.long)
    positions = (pasts[:, None] + torch.arange(TOKENS)).reshape(-1).to(x_in.device)
    q, kn = attention_inputs(w, heads, x_in[:n], r_in[:n], positions, rope)
    o_exact = torch.zeros((n, heads, VALUE_DIM), dtype=torch.float64, device=x_in.device)
    o_emu = torch.zeros((n, heads, VALUE_DIM), dtype=torch.float32, device=x_in.device) if policy else None
    for b, (rid, past) in enumerate(slots):
        rows = slice(TOKENS * b, TOKENS * (b + 1))
        tk = selected_keys(pool_k, table, int(rid), int(past), kn[rows], lists[rows])
        o_exact[rows] = exact_heads(q[rows], tk)[0]
        if policy is not None:
            o_emu[rows] = emulate_items(q[rows], tk, policy.segments, policy.item_form)
    return RankGolden(staged=project(o_exact, w, heads, "staged"), pure=project(o_exact, w, heads, "pure"),
                      emulated=project(o_emu, w, heads, "staged") if policy is not None else None, step_k=kn, q=q)


def combine_ranks(parts: Sequence[torch.Tensor], form: str) -> torch.Tensor:
    """The attention rows from the seven attention ranks' partials in rank order: ``staged`` FP32 sum of the BF16
    records then BF16; ``pure`` FP64 sum."""

    if form == "pure":
        return torch.stack([p.double() for p in parts]).sum(0)
    acc = torch.zeros_like(parts[0], dtype=torch.float32)
    for p in parts:
        acc = acc + p.float()
    return ref.bf16_round(acc)


def gather_partials(part: torch.Tensor, rank: int, group=None) -> list[torch.Tensor]:
    """Collective (every rank, rank0 with zeros): the partials of ranks 1..7 in rank order."""

    import torch.distributed as dist

    if part.dtype not in (torch.float32, torch.float64):
        raise TypeError(f"partials are FP32 or FP64, got {part.dtype}")
    bufs = [torch.empty_like(part) for _ in range(WORLD)]
    dist.all_gather(bufs, part.contiguous(), group=group)
    return bufs[1:]


# ============================================================================================ gate
@dataclass
class AttentionReport:
    failures: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)


GATE_ABSOLUTE = "absolute"  # the service distribution: K history E4M3(randn x 1.0), the real top-k, any history
GATE_RELATIVE = "relative"  # a stress distribution: no worse than the item numerics themselves by more than 10%
CONTRACT_MARGIN = 1.1
SERVICE_K_SCALE = 1.0  # the K history scale of the service distribution (test_ia_moe_q8_dcp8_tp8)


def gate_mode(*, k_scale: float, shape: str) -> str:
    """The gate of a call: the absolute ATTN_MAX_REL on the service distribution (K history E4M3(randn x 1.0) as
    test_ia_moe_q8_dcp8_tp8 and the real top-k selection, at every history length: 4K, 128K, 1M, mixed); the relative
    gate on the stress distributions (another K scale, the other selection shapes)."""

    if k_scale == SERVICE_K_SCALE and shape == "topk":
        return GATE_ABSOLUTE
    return GATE_RELATIVE


def attention_gate(rows: torch.Tensor, golden: torch.Tensor, n_requests: int, *, pure: torch.Tensor | None = None,
                   emulated: torch.Tensor | None = None, mode: str = GATE_ABSOLUTE,
                   floor_gate: bool = False) -> AttentionReport:
    """The hard gate on every request's eight rows (finite, relative L2 to the ``staged`` golden):
    absolute  rel <= ATTN_MAX_REL;
    relative  rel <= max(ATTN_MAX_REL, CONTRACT_MARGIN x floor), floor = the request's distance of the item-numerics
              emulation (``emulated``, same inputs) to the golden;
    with ``floor_gate`` also rel <= CONTRACT_MARGIN x floor in either mode (no worse than the emulated arithmetic by
    more than 10% at any distribution).
    Reported: the requests beyond ATTN_MAX_REL, the distances to the pure golden and to the emulation, the item floor,
    the ratio rel / floor."""

    if mode not in (GATE_ABSOLUTE, GATE_RELATIVE):
        raise ValueError(f"gate mode {mode!r}")
    if (mode == GATE_RELATIVE or floor_gate) and emulated is None:
        raise ValueError("the relative gate and the floor gate need the item-numerics emulation")
    rep = AttentionReport()
    got = rows[: TOKENS * n_requests]
    if not bool(torch.isfinite(got.float()).all()):
        rep.failures.append("attention rows are not finite")
    rel = rel_l2_requests(got, golden, n_requests)
    rep.stats["gate_mode"] = mode
    rep.stats["floor_gate"] = floor_gate
    rep.stats["attn_rel_l2_max"] = float(rel.max())
    rep.stats["attn_rel_l2_median"] = float(rel.median())
    rep.stats["requests_beyond_contract"] = int((rel > ATTN_MAX_REL).sum())
    for name, other in (("pure", pure), ("emulated", emulated)):
        if other is not None:
            r = rel_l2_requests(got, other, n_requests)
            rep.stats[f"attn_rel_l2_{name}_max"] = float(r.max())
            rep.stats[f"attn_rel_l2_{name}_median"] = float(r.median())
    bound = torch.full_like(rel, ATTN_MAX_REL)
    if emulated is not None:  # the item numerics' own distance to the golden (E4M3 P, the tile outputs, MXFP8 O image)
        floor = rel_l2_requests(emulated, golden, n_requests)
        ratio = rel / floor.clamp_min(1e-30)
        rep.stats["contract_floor_max"] = float(floor.max())
        rep.stats["contract_floor_median"] = float(floor.median())
        rep.stats["requests_over_gate_by_contract"] = int((floor > ATTN_MAX_REL).sum())
        rep.stats["ratio_to_floor_max"] = float(ratio.max())
        rep.stats["ratio_to_floor_median"] = float(ratio.median())
        if mode == GATE_RELATIVE:
            bound = torch.maximum(bound, CONTRACT_MARGIN * floor)
        if floor_gate:
            bound = torch.minimum(bound, CONTRACT_MARGIN * floor) if mode == GATE_ABSOLUTE else CONTRACT_MARGIN * floor
    rep.stats["gate_bound_min"] = float(bound.min())
    rep.stats["gate_bound_max"] = float(bound.max())
    for b in (rel > bound).nonzero().flatten().tolist():
        rep.failures.append(f"request {b}: attention rel L2 {float(rel[b]):.4f} vs the exact-softmax golden > "
                            f"{float(bound[b]):.4f} ({mode} gate{', floor gate' if floor_gate else ''})")
    return rep


__all__ = [
    "ATTN_MAX_REL",
    "SHAPES",
    "ITEM_FORMS",
    "AttentionReport",
    "CounterReport",
    "HeaderWords",
    "Policy",
    "RankGolden",
    "SelectionRow",
    "TokenKeys",
    "CONTRACT_MARGIN",
    "GATE_ABSOLUTE",
    "GATE_RELATIVE",
    "SERVICE_K_SCALE",
    "attention_gate",
    "attention_inputs",
    "check_header",
    "check_selections",
    "combine_ranks",
    "counter_model",
    "decode_ag_rows",
    "decode_rs_slice",
    "decode_selection_records",
    "emulate_items",
    "encode_ag_records",
    "encode_rs_records",
    "encode_selection_records",
    "exact_heads",
    "exact_segments",
    "gate_mode",
    "gather_partials",
    "header_words",
    "item_segments",
    "make_selections",
    "merge_exact",
    "model_mismatch",
    "owner_major",
    "policy_for",
    "policy_from_dump",
    "project",
    "rank_golden",
    "row_blocks",
    "segment_tiles",
    "selected_keys",
    "selection_count",
]
