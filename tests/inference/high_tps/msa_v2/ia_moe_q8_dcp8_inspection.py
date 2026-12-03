"""Read-only views of the per-rank arenas of the eight-rank layer stack (``ia_moe_q8_dcp8``) for its tests.

The module's ``run()`` does not return the block selection or the per-layer intermediates of a call. They live in this
rank's arenas of the layers' pool slots: the selection records, the index input image, the index projection rows and
the index Q records, the attention Q all-gather records, the attention items' PV records, the COMBINE output image, the
output projection's reduce-scatter records and the attention all-gather records (the complete attention output row of a
layer) in the IA arena; the all-gather packets of the MoE hidden rows, the MoE input's normalization factors and the
experts' activations of the rank's slice in the MoE arena. A small host-only extension
(``_ia_moe_q8_dcp8_inspection.cpp``, built from the production ABI headers, nothing added to the production code) takes
the arena of a layer from the argument blob the module launched the layer with and copies byte ranges out of it; the
layout constants and record offsets come from the same headers. ``ArgumentRecorder`` captures those blobs while the
module's ``run()`` builds them.
"""

from __future__ import annotations

import hashlib
import os
from functools import lru_cache
from pathlib import Path
from typing import Callable, Sequence

import torch
import torch.distributed as dist

_SOURCE = Path(__file__).with_name("_ia_moe_q8_dcp8_inspection.cpp")


def _headers() -> Path:
    import inference.high_tps.msa_v2.tp8.ia_moe_q8_dcp8 as module

    return Path(module.__file__).resolve().parent / "csrc" / "include" / "sm103"


def _build():
    from torch.utils import cpp_extension

    include = _headers()
    digest = hashlib.sha256(_SOURCE.read_bytes())
    for header in sorted(include.glob("*.h")):
        digest.update(header.name.encode())
        digest.update(header.read_bytes())
    return cpp_extension.load(
        name=f"high_tps_msa_v2_dcp8_inspection_{digest.hexdigest()[:12]}",
        sources=[str(_SOURCE)],
        extra_include_paths=[str(include)],
        extra_cflags=["-O2", "-std=c++17"],
        with_cuda=True,
        verbose=False,
    )


@lru_cache(maxsize=1)
def extension():
    """The inspection extension, built once per node (the node's first process builds, the others load after it)."""

    if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() == 1:
        return _build()
    built = _build() if int(os.environ.get("LOCAL_RANK", dist.get_rank())) == 0 else None
    dist.barrier()
    return built if built is not None else _build()


class ArgumentRecorder:
    """Stands in for a planned stack's extension object and keeps the IA / MoE argument blobs of the last ``run()``.

    Every attribute is the extension's; ``ia_args`` / ``moe_args`` also append the blob they return, one per layer in
    call order."""

    def __init__(self, ext) -> None:
        self._ext = ext
        self.ia: list[bytes] = []
        self.moe: list[bytes] = []

    def __getattr__(self, name: str):
        return getattr(self._ext, name)

    def clear(self) -> None:
        self.ia.clear()
        self.moe.clear()

    def ia_args(self, *args):
        blob = self._ext.ia_args(*args)
        self.ia.append(blob)
        return blob

    def moe_args(self, *args):
        blob = self._ext.moe_args(*args)
        self.moe.append(blob)
        return blob


def _affine_records(read: Callable[[int, int], torch.Tensor], offset_of: Callable[..., int], dims: Sequence[int],
                    record_bytes: int) -> torch.Tensor:
    """The 16-B records of a region as int32 ``[*dims, 4]``, with the strides of the production offset function
    ``offset_of`` (one argument per dimension; checked affine at every corner of the index box)."""

    n = len(dims)
    base = offset_of(*([0] * n))
    strides = []
    for i in range(n):
        unit = [0] * n
        unit[i] = 1 if dims[i] > 1 else 0
        strides.append(offset_of(*unit) - base)
    for corner in range(1 << n):
        idx = [(dims[i] - 1) if (corner >> i) & 1 else 0 for i in range(n)]
        want = base + sum(k * s for k, s in zip(idx, strides))
        if offset_of(*idx) != want:
            raise AssertionError(f"record region of {offset_of} is not affine at {idx}")
    if any(s % 4 or s < 0 for s in strides):
        raise AssertionError(f"record strides {strides} are not word strides")
    last = base + sum((d - 1) * s for d, s in zip(dims, strides))
    words = read(base, last - base + record_bytes).view(torch.int32)
    return torch.as_strided(words, (*dims, record_bytes // 4), (*(s // 4 for s in strides), 1))


def _epoch(read: Callable[[int, int], torch.Tensor], offset: int, grid: int, what: str) -> int:
    words = read(offset, 4 * grid).view(torch.int32)
    first = int(words[0])
    if not bool((words == first).all()):
        raise AssertionError(f"{what}: the per-CTA epoch words differ: {sorted(set(words.tolist()))}")
    return first


class LayerArenas:
    """This rank's IA and MoE arenas of one layer of the last call (decoded views)."""

    def __init__(self, ia_blob: bytes, moe_blob: bytes) -> None:
        self._ext = extension()
        self._ia_blob, self._moe_blob = ia_blob, moe_blob
        self.ia = dict(self._ext.ia_layout())
        self.moe = dict(self._ext.moe_layout())
        self.tokens = int(self.ia["tokens"])

    def _read_ia(self, offset: int, nbytes: int) -> torch.Tensor:
        return self._ext.read_ia(self._ia_blob, int(offset), int(nbytes))

    def _read_moe(self, offset: int, nbytes: int) -> torch.Tensor:
        return self._ext.read_moe(self._moe_blob, int(offset), int(nbytes))

    def ia_epoch(self) -> int:
        """The IA arena's epoch (every CTA word equal): the tag of the layer's records of the call."""

        return _epoch(self._read_ia, self.ia["epoch"], self.ia["grid"], "IA arena")

    def moe_epoch(self) -> int:
        return _epoch(self._read_moe, self.moe["epoch"], self.moe["grid"], "MoE arena")

    def selection_records(self) -> torch.Tensor:
        """int32 ``[tokens, records, 4]``: record 0 = (counts of ranks 0..3, counts of ranks 4..7, nloc | C << 8, tag),
        records 1.. = this rank's ascending local slots, six uint16 in words 0..2, tag in word 3."""

        return _affine_records(self._read_ia, self._ext.selrec_off, (self.tokens, self.ia["sel_rec_per_tok"]),
                               self.ia["record_bytes"])

    def index_image(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The MXFP8 image of the index input rows: codes uint8 ``[tokens, 7168]``, scale bytes ``[tokens, 224]`` (the
        instance's scale block is group-major, ``[224][tokens]``)."""

        t, h, g = self.tokens, self.ia["hidden"], self.ia["hidden_groups"]
        codes = self._read_ia(self.ia["xq_idx"], t * h).view(t, h)
        scales = self._read_ia(self.ia["xq_idx_scales"], g * t).view(g, t).t().contiguous()
        return codes, scales

    def index_projection(self) -> torch.Tensor:
        """BF16 ``[tokens, 384]``: this rank's index projection rows (its two index Q heads, then the index K head)."""

        t, cols = self.tokens, self.ia["idx_rows_local"]
        assert self.ia["qk_proj_tok"] == 2 * cols
        return self._read_ia(self.ia["qk_proj"], t * 2 * cols).view(torch.bfloat16).view(t, cols)

    def index_q_records(self, epoch: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The index Q inbox bank of the call (every rank's heads): codes uint8 ``[128, 64]`` and scales ``[128, 8]``
        of row ``16 t + head``, and the record tags int32 ``[128, records]``."""

        rows, recs = self.ia["q_rows"], self.ia["q_rec_per_row"]
        words = _affine_records(self._read_ia, self._ext.qrec_off, (1, 2, rows, recs), self.ia["record_bytes"])
        bank = words[0, epoch & 1]
        payload = bank[..., :3].contiguous().view(torch.uint8).view(rows, recs * 12)
        return payload[:, :64].contiguous(), payload[:, 64:72].contiguous(), bank[..., 3].contiguous()

    def attention_rows(self, epoch: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The layer's attention output row BF16 ``[tokens, 7168]`` from the all-gather records of bank ``epoch & 1``
        (owner ``o`` holds columns ``896 o ..``; six records of six BF16 per 32-column group, the last four zero), the
        record tags int32 ``[owner, tokens, records]`` and the padding halves."""

        t, w = self.tokens, self.ia["world"]
        per_tok, per_group = self.ia["ag_rec_per_tok"], self.ia["ag_rec_per_group"]
        words = _affine_records(self._read_ia, self._ext.inbox2_off, (2, w, t, per_tok), self.ia["record_bytes"])
        bank = words[epoch & 1]
        groups = per_tok // per_group
        halves = bank[..., :3].contiguous().view(torch.int16).view(w, t, groups, per_group * 6)
        rows = halves[..., :32].reshape(w, t, groups * 32).permute(1, 0, 2).reshape(t, w * groups * 32)
        assert rows.shape[1] == self.ia["hidden"] and groups * 32 == self.ia["owner_rows"]
        return rows.contiguous().view(torch.bfloat16), bank[..., 3].contiguous(), halves[..., 32:].contiguous()

    def query_rows(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The attention Q all-gather inbox (the rows every rank's items read): E4M3 codes uint8 ``[tokens, 128,
        256]`` of every global query head (record ``l`` holds dims ``8 l .. 8 l + 7``) and the tags int32 ``[tokens,
        128, 32]``."""

        t, heads, lanes = self.tokens, self.ia["q_heads"], self.ia["head_dim"] // 8
        words = _affine_records(self._read_ia, self._ext.qag_off, (t, heads, lanes), self.ia["record_bytes"])
        codes = words[..., :2].contiguous().view(torch.uint8).view(t, heads, lanes * 8)
        return codes, words[..., 3].contiguous()

    def item_records(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The PV inbox of this rank's query heads: per (token, global split slot, head) the item's BF16 output
        ``[tokens, 24, 16, 192]`` (record ``r`` holds value dims ``16 (r // 4) + 2 (r % 4) + {0, 1}`` in word 0 and
        ``+ 8`` in word 1), the log2-sum-exp word of every record FP32 ``[tokens, 24, 16, 48]`` and the tags ``[tokens,
        24, 16, 48]``; the slots at or beyond a token's split count hold the records of an older call."""

        t, slots, heads, recs = (self.tokens, self.ia["max_global_splits"], self.ia["heads"],
                                 self.ia["attn_rec_per_head"])
        rb = self.ia["record_bytes"]
        words = _affine_records(self._read_ia, lambda a, s, h, r: self._ext.pvin_off(a, s, h) + rb * r,
                                (t, slots, heads, recs), rb)
        halves = words[..., :2].contiguous().view(torch.int16).view(t, slots, heads, recs // 4, 4, 2, 2)
        values = halves.permute(0, 1, 2, 3, 5, 4, 6).reshape(t, slots, heads, recs * 4)  # [d >> 4][word][r % 4][half]
        assert values.shape[-1] == self.ia["value_dim"]
        lse = words[..., 2].contiguous().view(torch.float32)
        return values.contiguous().view(torch.bfloat16), lse, words[..., 3].contiguous()

    def o_image(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """The COMBINE output, the MXFP8 image of the BF16 head outputs of this rank's heads: codes uint8 ``[tokens,
        3072]`` (head ``h`` at ``192 h ..``; record ``r`` of a 32-dim group holds dims ``4 r ..`` in word 0 and ``16 +
        4 r ..`` in word 1), UE8M0 scale bytes ``[tokens, 96]`` (word 2 = the scale as BF16 bits, ``0x40`` for scale
        byte 0), the scale words of the four records ``[tokens, 96, 4]`` and their tags ``[tokens, 96, 4]``."""

        t, groups, rb = self.tokens, self.ia["oproj_groups"], self.ia["record_bytes"]
        words = _affine_records(self._read_ia, lambda a, g, r: self._ext.orec_off(g, a, r), (t, groups, 4), rb)
        codes = words[..., :2].contiguous().view(torch.uint8).view(t, groups, 4, 2, 4).permute(0, 1, 3, 2, 4)
        s16 = words[..., 2].contiguous()
        scales = torch.where(s16[..., 0] == 0x40, torch.zeros_like(s16[..., 0]), (s16[..., 0] >> 7) & 0xFF)
        return codes.reshape(t, groups * 32).contiguous(), scales.to(torch.uint8), s16, words[..., 3].contiguous()

    def rs_records(self, epoch: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The OPROJ reduce-scatter inbox of bank ``epoch & 1``: every source rank's BF16 partial of this rank's
        output rows ``[src, tokens, 896]`` (chunk ``c`` record ``r`` holds rows ``64 c + 6 r .. + 5``, the last record
        rows 60..63 and two zero halves), the tags ``[src, tokens, 14, 11]`` and the padding halves ``[src, tokens,
        14, 2]``."""

        w, t, chunks, recs = self.ia["world"], self.tokens, self.ia["owner_chunks"], self.ia["rs_rec_per_tok"]
        elems, rb = self.ia["rs_rec_elems"], self.ia["record_bytes"]
        assert elems == 6 and recs * elems == 64 + 2 and chunks * 64 == self.ia["owner_rows"]
        words = _affine_records(self._read_ia, lambda s, c, a, r: self._ext.inbox1_off(epoch, s, c, a, r),
                                (w, chunks, t, recs), rb)
        halves = words[..., :3].contiguous().view(torch.int16).view(w, chunks, t, recs * elems).permute(0, 2, 1, 3)
        rows = halves[..., :64].reshape(w, t, chunks * 64)
        return (rows.contiguous().view(torch.bfloat16), words[..., 3].permute(0, 2, 1, 3).contiguous(),
                halves[..., 64:].contiguous())

    def hidden_rows(self, epoch: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The layer's MoE hidden row BF16 ``[tokens, 7168]`` from the all-gather packets of bank ``epoch & 1`` (owner
        ``o``, page ``p``: eight data records of eight BF16, rows ``896 o + 64 p + 8 r ..``, whose top bit carries the
        generation, and a header record with the displaced sign bits and the epoch), the generation bits of the data
        records int32 ``[owner, tokens, pages, 8]`` and the header tags ``[owner, tokens, pages]``."""

        t, w = self.tokens, self.ia["world"]
        per_page, packet, pages = self.moe["ag_rec_per_page"], self.moe["ag_packet_rec_per_page"], self.moe["ag_pages"]
        assert packet == per_page + 1 and pages * packet == self.moe["ag_rec_per_tok"]
        assert pages * self.moe["ag_rows_per_page"] == self.moe["owner_rows"]
        assert per_page * 8 == self.moe["ag_rows_per_page"]
        words = _affine_records(self._read_moe, self._ext.moe_inbox2_off, (2, w, t, pages * packet),
                                self.moe["record_bytes"])
        bank = words[epoch & 1].reshape(w, t, pages, packet, 4)
        data, header = bank[..., :per_page, :].clone(), bank[..., per_page, :]
        generation = (data[..., 3] >> 31) & 1
        signs = (header[..., 0:1] >> torch.arange(per_page, device=data.device, dtype=torch.int32)) & 1
        data[..., 3] = (data[..., 3] & 0x7FFFFFFF) | (signs << 31)
        rows = data.view(torch.int16).reshape(w, t, pages * per_page * 8).permute(1, 0, 2).reshape(t, -1)
        assert rows.shape[1] == self.ia["hidden"]
        return rows.contiguous().view(torch.bfloat16), generation.contiguous(), header[..., 3].contiguous()

    def norm_factors(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The MoE input's reciprocal-root statistic of every token (FP32 ``[tokens, 1]``, replica 0) and its tags."""

        rec = _affine_records(self._read_moe, self._ext.norm_rs_off, (self.tokens, 1), self.moe["record_bytes"])[:, 0]
        return rec[:, 0].contiguous().view(torch.float32).view(self.tokens, 1), rec[:, 1].contiguous()

    def routed_activations(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The routed experts' activations of this rank's slice, FP32 ``[tokens, 4, 640]`` (selection order of the
        token's route; channel ``16 c + 3 k`` .. ``+ 2`` in record ``6 c + k``, the sixth record of 16 channels holding
        one), and the record tags ``[tokens, 4, records]``."""

        sel, f, n = self.moe["top_experts"], self.moe["routed_f"], self.moe["act_routed_records"]
        rb = self.moe["record_bytes"]
        words = _affine_records(self._read_moe, lambda s, t, r: self._ext.act_routed_off(s, t) + rb * r,
                                (sel, self.tokens, n), rb)
        vals = words[..., :3].contiguous().view(torch.float32)  # [sel, tok, rec, 3]
        r = torch.arange(n, device=vals.device)
        c0 = 16 * (r // 6) + 3 * (r % 6)
        full = (r % 6) < 5
        h = torch.zeros(sel, self.tokens, f, device=vals.device)
        h[:, :, c0] = vals[..., 0]
        h[:, :, c0[full] + 1] = vals[:, :, full, 1]
        h[:, :, c0[full] + 2] = vals[:, :, full, 2]
        return h.permute(1, 0, 2).contiguous(), words[..., 3].permute(1, 0, 2).contiguous()

    def shared_activation(self) -> torch.Tensor:
        """The shared expert's BF16 activation row of this rank's slice, as FP32 ``[tokens, 640]``."""

        f = self.moe["shared_f"]
        return self._read_moe(self.moe["act"], self.tokens * f * 2).view(torch.bfloat16).view(self.tokens, f).float()


__all__ = ["ArgumentRecorder", "LayerArenas", "extension"]
