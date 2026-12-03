"""Stale-record fills of the multi-request TP7 attention (the ``stale`` check of tp7_batch_validation).

Three segment copies of the attention keep self-validating 16-B records in slot bytes that other formats also write:
the OPROJ pair buffer (the slot's panel region, MegaArgs::panel_partial, [kNCap][kH] FP32) and the PV record slots of
every token (kPvIn of the main IA arena for heads 0..15 and of the tail IA arena for the tail heads, at
pvin_off(tok, slot, h): [kNCap][24 slots][16 heads][48 records]). A reader takes a record only when its checked words
carry the call's slot epoch e (the arena's epoch word after the call's entry advance: the word before the call + 1).
The formats, from the copies' headers (``csrc/attn_<segment>/include/sm103``):

attn_b5_8    ia_m3_sync.cuh rec_tag, ia_tp7m_item.cuh seg_rec_at / seg_lse_at, ia_tp7m_oproj.cuh: rec_tag(e) =
             0xFFA00000 | (e & 0x1FFFFF), e the main arena's epoch for every head. Pair records {FP32, FP32, e,
             rec_tag(e)} over panel bytes [0, 56 x 64 KiB); value records {BF16x2, BF16x2, e, rec_tag(e)} at records
             0..47 of PV slots 0..1; lse records {lse, e, 0x7FB15E5E, rec_tag(e)} at record 0 of PV slots 4..5.
attn_b9_16   ia_m3_sync.cuh nonfinite_tag, ia_tp7m_item.cuh seg_chunk_rec, ia_tp7m_oproj.cuh pair_flag:
             nonfinite_tag(e) = 0x7FC00000 | (e & 0x3FFFFF) | (e & 0x400000) << 9 and seg_check(e) = 0x7FA5D200 |
             e >> 23, e the epoch of the record's arena (main or tail). Segment records at records 0..23 of PV slots
             0..3, four per 16-dim chunk: records 0..2 hold eight BF16 pairs and a zero pad, tagged; record 3 {0, lse,
             seg_check(e), nonfinite_tag(e)}, the reader testing words 2 and 3 of record 3; the pair flag of tile t
             {nonfinite_tag(e), t, 0x7FA5C3E1, e} (main epoch) at panel byte (56 + t) x 64 KiB, all four words tested.
attn_b17_32  ia_tp7m_oproj.cuh wide_split_rec / pair_tag_rec: rec_tag_nan(e) = ~e | 0xFFC00000 (main epoch); in the
             panel's token row 511, record i < 56 the split record {i, rec_tag_nan(e), 0x5A175A17, e}, record
             56 (1 + g) + t the pair tag of group g, tile t {t + 256 g, rec_tag_nan(e), 0x7A9E7A9E, e}, all four
             words tested.

Every fill class writes the whole panel region and both PV regions: a background of finite FP32 words, then the copy's
own records with one or more checked words of another epoch or value (stale classes), or the words of the other
formats, including the other copies' records of the call's epoch at their own positions (foreign classes). The
payload words of a written record are FP32 values far from any the call computes (an lse of 1000 outweighs every real
segment), so a record taken by mistake changes the output. ``forged`` lists the records the copy would take for
current ones, which no fill may contain.
"""

from __future__ import annotations

import struct

import torch

TOKENS = 512  # kNCap
HIDDEN = 7168  # kH
PANEL_BYTES = TOKENS * HIDDEN * 4  # slot_layout.h kPanelBytes: the [kNCap][kH] FP32 pair buffer (2 MiB multiple)
PV_SLOTS, PV_HEADS, PV_RECS = 24, 16, 48  # ia_m3_abi.h kMaxGlobalSplits, kMaxHeads, kAttnRecPerHead
PV_IN_BYTES = TOKENS * PV_SLOTS * PV_HEADS * PV_RECS * 16  # kPvIn region: kSelRec less this (2 MiB multiple)
TILES = 56  # Wo tiles of 128 rows

B5_8_PAIR_RECS = TILES * 65536 // 16  # pair records over panel bytes [0, 56 x 64 KiB)
B5_8_LSE_MAGIC = 0x7FB15E5E
B9_16_FLAG_MAGIC = 0x7FA5C3E1
B9_16_CHECK_MAGIC = 0x7FA5D200
B9_16_FLAG0 = TILES * 65536 // 16  # the pair flag of tile t: panel record (56 + t) x 4096
B9_16_CHUNK_RECS, B9_16_CHUNKS = 4, 6  # records of a 16-dim chunk; chunks of a PV slot (records 0..23)
B17_32_ROW = (TOKENS - 1) * HIDDEN * 4 // 16  # panel record of token row 511
B17_32_ROW_RECS = HIDDEN * 4 // 16
B17_32_SPLIT_MAGIC = 0x5A175A17
B17_32_PAIR_MAGIC = 0x7A9E7A9E

SEGMENTS = ("b5_8", "b9_16", "b17_32")  # the copies with self-validating records in the panel and PV regions
# The epoch distance at which the copy's tag repeats: a record of epoch e - ALIAS carries the call's tag and differs
# only in its epoch (or check) word.
ALIAS = {"b5_8": 1 << 21, "b9_16": 1 << 23, "b17_32": 1 << 22}
STALE = ("previous-epoch", "epoch-alias", "tag-mismatch", "other-word")
FOREIGN = ("fp32-words", "nan-words", "bf16-pairs", "other-formats")
SLAB_LAST_EPOCH = "slab-last-epoch"  # the slab poison with the last call's epoch words (not a fill of this module)
CLASSES = (*STALE, *FOREIGN, SLAB_LAST_EPOCH)

M32 = 0xFFFFFFFF


def f32(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


X, Y, Z, LSE = f32(10000.0), f32(-123.0), f32(7.5), f32(1000.0)
BF16_PAIR = 0x46FAC2F6  # two finite BF16 values, 32000 and -123
POS_INF, NEG_INF = 0x7F800000, 0xFF800000


def rec_tag(e: int) -> int:
    return 0xFFA00000 | (e & 0x1FFFFF)


def nonfinite_tag(e: int) -> int:
    return 0x7FC00000 | (e & 0x3FFFFF) | ((e & 0x400000) << 9)


def seg_check(e: int) -> int:
    return B9_16_CHECK_MAGIC | ((e & M32) >> 23)


def rec_tag_nan(e: int) -> int:
    return (~e | 0xFFC00000) & M32


def _i32(w: int) -> int:
    w &= M32
    return w - (1 << 32) if w >= 1 << 31 else w


def _words(t: torch.Tensor, *words: int) -> torch.Tensor:
    return torch.tensor([_i32(w) for w in words], dtype=torch.int32, device=t.device)


def _put(t: torch.Tensor, *words: int) -> None:
    """Every 16-B record of ``t`` (int32 [..., 4]) set to ``words``."""
    t[...] = _words(t, *words)


def _alternate(t: torch.Tensor, even: tuple[int, ...], odd: tuple[int, ...]) -> None:
    flat = t.view(-1, 4)
    _put(flat[0::2], *even)
    _put(flat[1::2], *odd)


def views(panel: torch.Tensor, pv_main: torch.Tensor, pv_tail: torch.Tensor):
    """int32 record views [records, 4] of a panel region and [tokens, slot, head, record, 4] of two PV regions (any
    byte tensors of whole tokens)."""
    return (panel.view(torch.int32).view(-1, 4),
            *(p.view(torch.int32).view(-1, PV_SLOTS, PV_HEADS, PV_RECS, 4) for p in (pv_main, pv_tail)))


def _chunks(pv: torch.Tensor) -> torch.Tensor:
    """attn_b9_16's segment records of a PV region: [tokens, slot 4, head, chunk 6, record 4, 4]."""
    return pv[:, :4, :, :B9_16_CHUNK_RECS * B9_16_CHUNKS].unflatten(3, (B9_16_CHUNKS, B9_16_CHUNK_RECS))


def _flags(panel: torch.Tensor) -> torch.Tensor:
    return panel[B9_16_FLAG0::4096][:TILES]


def _row(panel: torch.Tensor) -> torch.Tensor:
    return panel[B17_32_ROW:B17_32_ROW + B17_32_ROW_RECS]


def _row_word0(t: torch.Tensor, tile_shift: int = 0) -> torch.Tensor:
    """Word 0 of attn_b17_32's records of token row 511: i for split record i < 56, t + 256 g for the pair tag of
    group g, tile t at 56 (1 + g) + t (``tile_shift``: the tile word of another tile)."""
    i = torch.arange(B17_32_ROW_RECS, device=t.device)
    tile = (i % TILES + tile_shift) % TILES
    return torch.where(i < TILES, tile, tile + 256 * (i // TILES - 1)).to(torch.int32)


def _b5_8(panel, pv_main, pv_tail, *, word: int, tag: int) -> None:
    """attn_b5_8's pair, value and lse records with epoch word ``word`` and tag rec_tag(``tag``)."""
    _put(panel[:B5_8_PAIR_RECS], X, Y, word, rec_tag(tag))
    for pv in (pv_main, pv_tail):
        _put(pv[:, :2], BF16_PAIR, BF16_PAIR, word, rec_tag(tag))
        _put(pv[:, 4:6, :, 0], LSE, word, B5_8_LSE_MAGIC, rec_tag(tag))


def _b9_16_records(pv: torch.Tensor, *, check: int, tag: int, data_tag: int | None = None) -> None:
    c = _chunks(pv)
    _put(c[..., :3, :], BF16_PAIR, BF16_PAIR, BF16_PAIR, nonfinite_tag(tag if data_tag is None else data_tag))
    c[..., 2, 2] = 0
    _put(c[..., 3, :], 0, LSE, seg_check(check), nonfinite_tag(tag))


def _b9_16_flags(panel: torch.Tensor, *, word: int, tag: int, tile_shift: int = 0) -> None:
    f = _flags(panel)
    _put(f, nonfinite_tag(tag), 0, B9_16_FLAG_MAGIC, word)
    f[:, 1] = (torch.arange(TILES, device=f.device) + tile_shift) % TILES


def _b17_32(panel: torch.Tensor, *, word: int, tag: int, tile_shift: int = 0) -> None:
    row = _row(panel)
    _put(row[:TILES], 0, rec_tag_nan(tag), B17_32_SPLIT_MAGIC, word)
    _put(row[TILES:], 0, rec_tag_nan(tag), B17_32_PAIR_MAGIC, word)
    row[:, 0] = _row_word0(row, tile_shift)


def _background(panel, pv_main, pv_tail) -> None:
    for t in (panel, pv_main, pv_tail):
        _put(t, X, Y, Z, X)


def own(seg: str, panel, pv_main, pv_tail, e: int, e_tail: int, *, word: int = 0, tag: int = 0,
        tile_shift: int = 0) -> None:
    """The copy's own records at every position, of the call's epochs moved by ``word`` in the epoch (or check)
    word and by ``tag`` in the tag word; ``tile_shift``: the tile word of another tile (attn_b9_16's flags,
    attn_b17_32's records). All zero: the call's current records (a positive control of ``forged``)."""
    if seg == "b5_8":
        _b5_8(panel, pv_main, pv_tail, word=e + word, tag=e + tag)
    elif seg == "b9_16":
        for pv, ea in ((pv_main, e), (pv_tail, e_tail)):
            _b9_16_records(pv, check=ea + word, tag=ea + tag)
        _b9_16_flags(panel, word=e + word, tag=e + tag, tile_shift=tile_shift)
    elif seg == "b17_32":
        _b17_32(panel, word=e + word, tag=e + tag, tile_shift=tile_shift)
    else:
        raise ValueError(f"no self-validating records in segment {seg}")


def _other_formats(seg: str, panel, pv_main, pv_tail, e: int, e_tail: int) -> None:
    """Every other copy's records of the call's epochs at their positions, and other formats' words of the call's
    epoch at the copy's own positions."""
    _b5_8(panel, pv_main, pv_tail, word=e, tag=e)
    for pv, ea in ((pv_main, e), (pv_tail, e_tail)):
        _b9_16_records(pv, check=ea, tag=ea)
    _b9_16_flags(panel, word=e, tag=e)
    _b17_32(panel, word=e, tag=e)
    if seg == "b5_8":
        tile = torch.arange(B5_8_PAIR_RECS, device=panel.device) % TILES
        pair = panel[:B5_8_PAIR_RECS]
        _alternate(pair, (0, rec_tag_nan(e), B17_32_SPLIT_MAGIC, e), (nonfinite_tag(e), 0, B9_16_FLAG_MAGIC, e))
        pair[0::2, 0] = tile[0::2].to(torch.int32)
        pair[1::2, 1] = tile[1::2].to(torch.int32)
        for pv, ea in ((pv_main, e), (pv_tail, e_tail)):
            c = pv[:, :4].unflatten(3, (PV_RECS // B9_16_CHUNK_RECS, B9_16_CHUNK_RECS))
            _put(c[..., :3, :], BF16_PAIR, BF16_PAIR, BF16_PAIR, nonfinite_tag(ea))
            c[..., 2, 2] = 0
            _put(c[..., 3, :], 0, LSE, seg_check(ea), nonfinite_tag(ea))
            _put(pv[:, 4:6, :, 0], 0, LSE, seg_check(ea), nonfinite_tag(ea))
    elif seg == "b9_16":
        f = _flags(panel)
        _put(f, 0, rec_tag_nan(e), B17_32_PAIR_MAGIC, e)
        f[:, 0] = torch.arange(TILES, device=f.device, dtype=torch.int32)
        for pv in (pv_main, pv_tail):
            _put(pv[:, :4], BF16_PAIR, BF16_PAIR, e, rec_tag(e))
    elif seg == "b17_32":
        row = _row(panel)
        _alternate(row, (nonfinite_tag(e), 0, B9_16_FLAG_MAGIC, e), (X, Y, e, rec_tag(e)))
        row[0::2, 1] = _row_word0(row)[0::2]
    else:
        raise ValueError(f"no self-validating records in segment {seg}")


def fill(cls: str, seg: str, panel, pv_main, pv_tail, e: int, e_tail: int) -> None:
    """Fill class ``cls`` of segment copy ``seg`` into the record views (``views``) before a call of main / tail
    arena epochs ``e`` / ``e_tail`` (each the arena's epoch word + 1)."""
    if seg not in SEGMENTS:
        raise ValueError(f"no self-validating records in segment {seg}")
    _background(panel, pv_main, pv_tail)
    a = ALIAS[seg]
    if cls == "previous-epoch":  # the stale records of the last call
        own(seg, panel, pv_main, pv_tail, e, e_tail, word=-1, tag=-1)
    elif cls == "epoch-alias":  # the call's tag, another epoch word
        own(seg, panel, pv_main, pv_tail, e, e_tail, word=-a, tag=-a)
    elif cls == "tag-mismatch":  # the call's epoch word, another tag
        own(seg, panel, pv_main, pv_tail, e, e_tail, word=0, tag=-1)
    elif cls == "other-word":  # the call's epoch and tag, another checked word
        if seg == "b5_8":  # the lse records' magic
            own(seg, panel, pv_main, pv_tail, e, e_tail, word=-1, tag=-1)
            for pv in (pv_main, pv_tail):
                _put(pv[:, 4:6, :, 0], LSE, e, e, rec_tag(e))
        else:  # the tile word; attn_b9_16's chunk records 0..2 of the call's tag, record 3 of the last call
            own(seg, panel, pv_main, pv_tail, e, e_tail, word=0, tag=0, tile_shift=1)
            if seg == "b9_16":
                for pv, ea in ((pv_main, e), (pv_tail, e_tail)):
                    _b9_16_records(pv, check=ea - 1, tag=ea - 1, data_tag=ea)
    elif cls == "fp32-words":
        for t in (panel, pv_main, pv_tail):
            _alternate(t, (X, 0x80000000, POS_INF, 0x7FFFFFFF), (NEG_INF, 0, Y, 0x7FC00000))
        for pv in (pv_main, pv_tail):
            pv[:, 0, :, 24, 0] = _i32(NEG_INF)  # the lse -inf of an item without a tile, + 384 of PV slot 0
    elif cls == "nan-words":
        for t in (panel, pv_main, pv_tail):
            _alternate(t, (0x7FC01234, 0xFFC05678, B9_16_FLAG_MAGIC, B17_32_SPLIT_MAGIC),
                       (B17_32_PAIR_MAGIC, rec_tag_nan(e), seg_check(e), 0x7FA5D3FF))
    elif cls == "bf16-pairs":
        for t in (panel, pv_main, pv_tail):
            _alternate(t, (0x3F80BF80, 0x7F80FF80, 0x7FC07FC0, 0x80000001), (0x47004700, 0xFF80FF80, 0x00010001,
                                                                             0x3C003C00))
    elif cls == "other-formats":
        _other_formats(seg, panel, pv_main, pv_tail, e, e_tail)
    else:
        raise ValueError(f"unknown fill class {cls}")


def _match(t: torch.Tensor, words: dict[int, int | torch.Tensor]) -> torch.Tensor:
    ok = torch.ones(t.shape[:-1], dtype=torch.bool, device=t.device)
    for j, w in words.items():
        ok &= t[..., j] == (w if isinstance(w, torch.Tensor) else _i32(w))
    return ok


def forged(seg: str, panel, pv_main, pv_tail, e: int, e_tail: int) -> list[str]:
    """The records of the views that copy ``seg`` would take as the current ones of a call of epochs ``e`` /
    ``e_tail``, counted per kind (empty: none)."""
    found: dict[str, int] = {}
    if seg == "b5_8":
        found["pair records"] = int(_match(panel[:B5_8_PAIR_RECS], {2: e, 3: rec_tag(e)}).sum())
        for name, pv in (("main", pv_main), ("tail", pv_tail)):
            found[f"{name} value records"] = int(_match(pv[:, :2], {2: e, 3: rec_tag(e)}).sum())
            found[f"{name} lse records"] = int(
                _match(pv[:, 4:6, :, 0], {1: e, 2: B5_8_LSE_MAGIC, 3: rec_tag(e)}).sum())
    elif seg == "b9_16":
        for name, pv, ea in (("main", pv_main, e), ("tail", pv_tail, e_tail)):
            found[f"{name} segment records"] = int(
                _match(_chunks(pv)[..., 3, :], {2: seg_check(ea), 3: nonfinite_tag(ea)}).sum())
        f = _flags(panel)
        found["pair flags"] = int(_match(f, {0: nonfinite_tag(e), 1: torch.arange(TILES, device=f.device,
                                                                                    dtype=torch.int32),
                                             2: B9_16_FLAG_MAGIC, 3: e}).sum())
    elif seg == "b17_32":
        row = _row(panel)
        found["split records"] = int(_match(row[:TILES], {0: _row_word0(row)[:TILES], 1: rec_tag_nan(e),
                                                          2: B17_32_SPLIT_MAGIC, 3: e}).sum())
        found["pair tags"] = int(_match(row[TILES:], {0: _row_word0(row)[TILES:], 1: rec_tag_nan(e),
                                                      2: B17_32_PAIR_MAGIC, 3: e}).sum())
    else:
        raise ValueError(f"no self-validating records in segment {seg}")
    return [f"{n} {k} would pass as current" for k, n in found.items() if n]


__all__ = [
    "CLASSES",
    "FOREIGN",
    "PANEL_BYTES",
    "PV_IN_BYTES",
    "SEGMENTS",
    "SLAB_LAST_EPOCH",
    "STALE",
    "fill",
    "forged",
    "nonfinite_tag",
    "own",
    "rec_tag",
    "rec_tag_nan",
    "seg_check",
    "views",
]
