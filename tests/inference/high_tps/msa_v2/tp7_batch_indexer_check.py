"""Gates of the rank-0 multi-request indexer on one call's outputs.

``check_index_call`` takes the call's inputs and views of its outputs and returns the failures of the functional index
checks, each boundary fed with the kernel's own upstream output:

* ``projection`` counts, against the exact projection of the kernel's own activation image (its MXFP8 codes and scales,
  when the views carry them; else of the image of the call's index input rows): the BF16 index projection of every token
  against the FP64 sum, counted as equal to BF16(FP32(exact)), one step away with a midpoint certificate, or other; the
  NVFP4 Q codes and scales of the kernel's Q image that differ from the exact projection's image; the tokens whose
  selection is off the exact FP64 scores of that image and the updated index keys beyond the score margin. The same
  counts from the index input rows (when known) and the activation codes that differ from their image are reported as
  well. The gate on these counts is relative to the whole-range kernel on the same cells
  (``tp7_batch_index_relative_gate``);
* ``q-image-cache`` per request: the NVFP4 Q image from the kernel's projection (a request some row of which sees more
  than 128 blocks), the roped K rows in the request's ring and the completed block's index keys at its page slot, bit
  for bit; page guard: no other KI slot and no other ring row changed;
* ``selection`` every token's selected IDs match the clamped FP16 score order of the kernel's Q image and updated
  index keys, including the forced window and lowest-ID tie breaking;
* ``records`` (when the records are given) the 23 records of every token, identical on the seven attention ranks, with
  the call's publication epoch;
* ``zeroed-rows`` (when the rows are given) every histogram row and every group-maximum row is zero after the call.

The eight-GPU validation (``tp7_batch_validation``) runs it on every gated call of rank 0: the views are the regions of
the layer's private index arena (``arena_views``, offsets of ``indexer_batch_abi.h`` mirrored by ``arena_offsets``) and
the pools, the selection is the one the attention ranks decode from their records.

``score_report`` checks the pre-selection keys exactly and reports distance from FP64 scores. The eight-GPU gate
reads the selected IDs from the attention records.

Inputs are plain tensors; the reference never calls the kernel.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from tests.inference.high_tps.msa_v2 import ia_moe_q8_dcp8_reference as dref
from tests.inference.high_tps.msa_v2 import tp7_batch_indexer_reference as ref



@dataclass
class IndexCall:
    """Inputs of one call (B requests, N = 8 B tokens)."""

    pasts: list[int]
    rids: list[int]
    x_idx: torch.Tensor | None     # [N, 7168]: the index input rows before NORM (None: no projection report)
    weights: dict                  # idx_wq, idx_wq_scales, idx_wk, idx_wk_scales, input_gamma, idx_q_gamma, idx_k_gamma,
                                   # idx_compress_query
    rope: torch.Tensor             # FP32 [>= max_context + 8, 64]
    block_table: torch.Tensor      # int32 [R, pitch]
    ring_before: torch.Tensor      # BF16 [R, 32, 128]
    ki_codes_before: torch.Tensor  # uint8 [32 S, 4, 64]
    ki_scales_before: torch.Tensor  # uint8 [32 S, 4, 8]
    force_begin: int
    force_end: int
    epoch: int | None              # publication epoch of the call (with the records)


@dataclass
class IndexViews:
    """The call's outputs: the kernel's intermediates and its updated pools."""

    qk: torch.Tensor               # BF16 [N, 2176]
    q_images: torch.Tensor         # uint8 [B, 9216]
    ids: torch.Tensor              # int32 [N, 128] (-1 padded)
    records: torch.Tensor | None   # int32 [7, N, 23, 4]: the kSelRec of each attention rank
    ring_after: torch.Tensor
    ki_codes_after: torch.Tensor
    ki_scales_after: torch.Tensor
    hist_rows: torch.Tensor | None  # any shape: the coarse and fine histogram rows of the call's tokens
    group_rows: torch.Tensor | None  # the group-maximum rows of the call's tokens
    xq_codes: torch.Tensor | None = None   # uint8 [N, 7168]: the kernel's activation image (MXFP8 codes)
    xq_scales: torch.Tensor | None = None  # uint8 [N, 224]: its UE8M0 scales


@dataclass
class Report:
    failures: list[str] = field(default_factory=list)
    certified: int = 0             # projection elements one BF16 step from BF16(FP32(exact)), midpoint certified
    other: int = 0                 # projection elements further from BF16(FP32(exact))
    tokens: int = 0                # tokens of the call
    exact_selections: int = 0      # tokens whose selection equals the exact top-k
    q_codes_off_exact: int = 0     # NVFP4 Q codes of the kernel's image off the exact projection's image
    q_scales_off_exact: int = 0    # its scale bytes off the exact projection's image
    selections_off_exact: int = 0  # tokens whose selection is off the exact projection's scores beyond the margin
    source: str = ""               # the activation image of the counts: "kernel" or "input rows"
    certified_rows: int = 0        # certified / other counted from the image of the index input rows (when known)
    other_rows: int = 0
    xq_codes_off_rows: int = -1    # kernel activation codes that differ from the image of the input rows

    def add(self, msg: str) -> None:
        if len(self.failures) < 64:
            self.failures.append(msg)


def xq_values(call: IndexCall) -> torch.Tensor:
    """The MXFP8 image values of Norm(x_idx) (the activation rule of the kernels)."""

    return dref.mx_image_values(dref.gemma_norm(call.x_idx.float(), call.weights["input_gamma"]))


def check_index_call(call: IndexCall, views: IndexViews) -> Report:
    rep = Report()
    w = call.weights
    kernel_image = views.xq_codes is not None and views.xq_scales is not None
    projection = kernel_image or call.x_idx is not None
    if projection:
        matrix = ref.index_matrix(w["idx_wq"], w["idx_wq_scales"], w["idx_wk"], w["idx_wk_scales"])
        xq_rows = xq_values(call) if call.x_idx is not None else None
        if kernel_image:
            xq = dref.mx_dequant(views.xq_codes, views.xq_scales).to(views.qk.device)
            rep.source = "kernel"
            if call.x_idx is not None:
                codes, _ = dref.mx_image(dref.gemma_norm(call.x_idx.float(), w["input_gamma"]))
                rep.xq_codes_off_rows = int((codes.to(views.xq_codes.device) != views.xq_codes).sum())
        else:
            xq, rep.source = xq_rows, "input rows"
    allowed_ki: set[int] = set()
    allowed_ring: set[int] = set()
    exact_images: dict[int, torch.Tensor] = {}
    for b, (past, rid) in enumerate(zip(call.pasts, call.rids)):
        rows = slice(8 * b, 8 * b + 8)
        qk = views.qk[rows]
        scored = ref.token_blocks(past, ref.TOKENS - 1) > ref.TOP_K  # else every selection is trivial: no Q image
        if projection:  # projection
            exact, mass = ref.projection_exact(xq[rows], matrix)
            other = int(ref.projection_failures(qk, exact, mass).sum())
            rep.other += other
            rep.certified += int((qk != exact.float().bfloat16()).sum()) - other
            if kernel_image and xq_rows is not None:
                ex_r, mass_r = ref.projection_exact(xq_rows[rows], matrix)
                other_r = int(ref.projection_failures(qk, ex_r, mass_r).sum())
                rep.other_rows += other_r
                rep.certified_rows += int((qk != ex_r.float().bfloat16()).sum()) - other_r
            if scored:
                qx, _ = ref.head_rows(exact.float().bfloat16().to(qk.device), w["idx_q_gamma"], w["idx_k_gamma"],
                                      call.rope, past)
                img_x, img_k = ref.q_image(qx).to(views.q_images.device), views.q_images[b]
                cx, ck = img_x[:8192], img_k[:8192]
                rep.q_codes_off_exact += int(((cx & 0xF) != (ck & 0xF)).sum()) + int(((cx >> 4) != (ck >> 4)).sum())
                rep.q_scales_off_exact += int((img_x[8192:] != img_k[8192:]).sum())
                exact_images[b] = img_x
        # q-image-cache (fed with the kernel's projection)
        q_rows, k_rows = ref.head_rows(qk, w["idx_q_gamma"], w["idx_k_gamma"], call.rope, past)
        if scored and not torch.equal(views.q_images[b], ref.q_image(q_rows)):
            rep.add(f"q-image-cache request {b}: Q image differs from the codec of the kernel's projection")
        up = ref.cache_update(call.ring_before[rid], k_rows, past, w["idx_compress_query"], call.block_table, rid)
        for s, row in up.ring_rows.items():
            allowed_ring.add(rid * ref.RING + s)
            if not torch.equal(views.ring_after[rid, s], row):
                rep.add(f"q-image-cache request {b}: ring row {s} differs")
        if up.block is not None:
            allowed_ki.add(up.slot)
            if not (torch.equal(views.ki_codes_after[up.slot], up.codes)
                    and torch.equal(views.ki_scales_after[up.slot], up.scales)):
                rep.add(f"q-image-cache request {b}: completed block {up.block} (slot {up.slot}) differs")
    for name, before, after in (("codes", call.ki_codes_before, views.ki_codes_after),
                                ("scales", call.ki_scales_before, views.ki_scales_after)):
        extra = ref.page_guard_failures(before, after, allowed_ki)
        if extra:
            rep.add(f"q-image-cache page guard: {len(extra)} KI {name} slots (first {sorted(extra)[:8]}) changed "
                    f"outside the completed blocks")
    ring_extra = ref.page_guard_failures(call.ring_before.reshape(-1, call.ring_before.shape[-1]),
                                         views.ring_after.reshape(-1, views.ring_after.shape[-1]), allowed_ring)
    if ring_extra:
        rep.add(f"q-image-cache page guard: {len(ring_extra)} ring rows (first {sorted(ring_extra)[:8]}) changed "
                f"outside the step's rows")
    # selection / records (fed with the kernel's Q image and the updated index keys)
    for b, (past, rid) in enumerate(zip(call.pasts, call.rids)):
        keys = ref.request_keys(ref.q_image_values(views.q_images[b]), views.ki_codes_after,
                                views.ki_scales_after, call.block_table, rid, past)
        scores_x = (ref.request_scores(ref.q_image_values(exact_images[b]), views.ki_codes_after, views.ki_scales_after,
                                       call.block_table, rid, past)[0] if b in exact_images else None)
        for t in range(8):
            n = 8 * b + t
            visible = ref.token_blocks(past, t)
            count = min(ref.TOP_K, visible)
            actual = views.ids[n, :count]
            why = ref.selection_failure(actual, keys, past, t, call.force_begin, call.force_end)
            if why:
                rep.add(f"selection request {b} token {t}: {why}")
            rep.tokens += 1
            if scores_x is not None and ref.selection_margin_failure(actual, scores_x, past, t, call.force_begin,
                                                                     call.force_end):
                rep.selections_off_exact += 1
            rep.exact_selections += int(why is None)
            if views.records is None:
                continue
            want = ref.selection_records(actual, visible, call.epoch)
            for peer in range(views.records.shape[0]):
                if not torch.equal(views.records[peer, n].cpu(), want):
                    rep.add(f"records request {b} token {t} peer {peer + 1}: records differ")
                    break
    # zeroed-rows
    if views.hist_rows is not None and bool((views.hist_rows != 0).any()):
        rep.add("zeroed-rows histogram rows are not zero after the call")
    if views.group_rows is not None and bool((views.group_rows != 0).any()):
        rep.add("zeroed-rows group-maximum rows are not zero after the call")
    return rep


# ----------------------------------------------------------------------------- the private index arena of a layer
# indexer_batch_abi.h (namespace m3idxb::priv; test_tp7_batch_indexer_layout pins these offsets to the header).
ARENA_GRID = 148  # m3batch::kGrid
ARENA_MAX_REQUESTS = 64  # m3batch::kMaxB
ARENA_TOKENS = 8 * ARENA_MAX_REQUESTS  # m3batch::kNCap
ARENA_LINE = 128
ARENA_CLAIM_WORDS = 8
ARENA_PROJ_TILES = ref.INDEX_ROWS // 128  # kTcTiles
ARENA_PROJ_PASSES = ARENA_TOKENS // 128  # kTcMaxPasses
ARENA_TOPK_SPLIT = 4
ARENA_COARSE_BINS = 256
ARENA_FINE_BINS = 2048
ARENA_SUM_BLOCKS = 16  # m3batch::kSumBlocks
Q_IMAGE_BYTES = 128 * 64 + 128 * 8
IMG_K_BLOCKS = 7168 // 128  # the activation token image: codes [56 K blocks][kNCap][128 B]
IMG_PAGES = 7168 // 256  # its scales [28 pages][kNCap][8 B]
QK_ROW_BYTES = ref.INDEX_ROWS * 2


def _align(v: int, a: int) -> int:
    return (v + a - 1) // a * a


def arena_offsets() -> dict[str, int]:
    """Byte offsets of the arena regions the gate reads: the BF16 projection rows [N][2176], the Q images [B][9216],
    the selected ids [N][128], the coarse / fine histogram rows [N][256 | 2048] u32 and the group-maximum rows."""

    g, b, n, line = ARENA_GRID, ARENA_MAX_REQUESTS, ARENA_TOKENS, ARENA_LINE
    claims = _align(g * 4, 1024)
    ticket_xq = _align(claims + (b + 1) * ARENA_CLAIM_WORDS * line, line)
    ticket_proj = _align(ticket_xq + b * 4, line)
    ticket_q = _align(ticket_proj + ARENA_PROJ_TILES * ARENA_PROJ_PASSES * 4, line)
    ticket_score = _align(ticket_q + b * 4, line)
    ticket_tok = _align(ticket_score + b * 4, line)
    ticket_owner = _align(ticket_tok + n * 4, line)
    stamp = _align(ticket_owner + 4, line)  # stamp X, Q, K, S: u32 [B] each
    for _ in range(4):
        stamp = _align(stamp + b * 4, line)
    stamp_tp = _align(stamp + 4, line)  # after the OWNER stamp
    ready = _align(stamp_tp + ARENA_PROJ_TILES * ARENA_PROJ_PASSES * 4, line)
    path_word = _align(ready + n * ARENA_TOPK_SPLIT * 4, line)
    hdr = _align(path_word + n * 4, 4096)
    tok_scales = _align(hdr + (7168 // 128) * n * 128, 4096)
    qk_rows = _align(tok_scales + (7168 // 256) * n * 8, 4096)
    q_image = _align(qk_rows + n * QK_ROW_BYTES, 4096)
    ids = _align(q_image + b * Q_IMAGE_BYTES, 4096)
    id_lengths = _align(ids + n * ref.TOP_K * 4, line)
    coarse = _align(id_lengths + n * 4, 4096)
    fine = _align(coarse + n * ARENA_COARSE_BINS * 4, 4096)
    quarter_rec = _align(fine + n * ARENA_FINE_BINS * 4, 4096)
    quarter_xchg = _align(quarter_rec + n * ARENA_TOPK_SPLIT * 16, 4096)
    group_max = _align(quarter_xchg + 2 * n * ARENA_TOPK_SPLIT * ref.TOP_K * 16, 4096)
    return {"img_codes": hdr, "img_scales": tok_scales, "qk_rows": qk_rows, "q_image": q_image, "ids": ids,
            "coarse_hist": coarse, "fine_hist": fine, "group_max": group_max}


def group_stride(max_context: int) -> int:
    """u32 words of one group-maximum row of a plan (request_table.h group_stride of its max_context)."""

    from inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_batch.interface import score_stride

    return -(-score_stride(max_context) // (4 * ARENA_SUM_BLOCKS)) * 4


def token_image(arena: torch.Tensor, n_tokens: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The call's activation token image (NORM output) of the arena: codes uint8 [N, 7168] (stored [56 K blocks][kNCap]
    [128 B], 16-B chunk c of token t at chunk c ^ (t & 7)) and UE8M0 scales uint8 [N, 224] (stored [28 pages][kNCap]
    [8 B]; indexer_batch_abi.h, indexer_tc_layout.h img_code_off / img_sf_off)."""

    off, n = arena_offsets(), n_tokens
    kb, pages = IMG_K_BLOCKS, IMG_PAGES
    codes = arena[off["img_codes"]:off["img_codes"] + kb * ARENA_TOKENS * 128].view(kb, ARENA_TOKENS, 8, 16)[:, :n]
    swz = torch.arange(8, device=arena.device)[None, :] ^ (torch.arange(n, device=arena.device)[:, None] & 7)
    codes = torch.gather(codes, 2, swz[None, :, :, None].expand(kb, n, 8, 16))
    scales = arena[off["img_scales"]:off["img_scales"] + pages * ARENA_TOKENS * 8].view(pages, ARENA_TOKENS, 8)[:, :n]
    return (codes.permute(1, 0, 2, 3).reshape(n, 7168).contiguous(),
            scales.permute(1, 0, 2).reshape(n, 224).contiguous())


def place_token_image(arena: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor) -> None:
    """Write an activation image (codes uint8 [N, 7168], scales uint8 [N, 224]) into the arena in the layout
    ``token_image`` reads (a reference call placed for the gate)."""

    off, n, kb, pages = arena_offsets(), codes.shape[0], IMG_K_BLOCKS, IMG_PAGES
    region = arena[off["img_codes"]:off["img_codes"] + kb * ARENA_TOKENS * 128].view(kb, ARENA_TOKENS, 8, 16)
    swz = torch.arange(8, device=arena.device)[None, :] ^ (torch.arange(n, device=arena.device)[:, None] & 7)
    region[:, :n] = torch.zeros_like(region[:, :n]).scatter_(
        2, swz[None, :, :, None].expand(kb, n, 8, 16), codes.view(n, kb, 8, 16).permute(1, 0, 2, 3).to(arena.device))
    sf = arena[off["img_scales"]:off["img_scales"] + pages * ARENA_TOKENS * 8].view(pages, ARENA_TOKENS, 8)
    sf[:, :n] = scales.view(n, pages, 8).permute(1, 0, 2).to(arena.device)


def arena_views(arena: torch.Tensor, n_requests: int, max_context: int) -> dict[str, torch.Tensor]:
    """The kernel's intermediates of a call of ``n_requests`` requests in a layer's arena (uint8 tensor): qk BF16
    [N, 2176], q_images uint8 [B, 9216], ids int32 [N, 128], hist_rows / group_rows int32 (the call's tokens), the
    activation image xq_codes / xq_scales (``token_image``)."""

    off, n = arena_offsets(), 8 * n_requests

    def region(at: int, nbytes: int) -> torch.Tensor:
        if at + nbytes > arena.numel():
            raise ValueError(f"arena of {arena.numel()} bytes holds no region [{at}, {at + nbytes})")
        return arena[at:at + nbytes]

    hist = torch.cat([region(off["coarse_hist"], n * ARENA_COARSE_BINS * 4),
                      region(off["fine_hist"], n * ARENA_FINE_BINS * 4)]).view(torch.int32)
    return {"qk": region(off["qk_rows"], n * QK_ROW_BYTES).view(torch.bfloat16).view(n, ref.INDEX_ROWS),
            "q_images": region(off["q_image"], n_requests * Q_IMAGE_BYTES).view(n_requests, Q_IMAGE_BYTES),
            "ids": region(off["ids"], n * ref.TOP_K * 4).view(torch.int32).view(n, ref.TOP_K),
            "hist_rows": hist,
            "group_rows": region(off["group_max"], n * group_stride(max_context) * 4).view(torch.int32),
            **dict(zip(("xq_codes", "xq_scales"), token_image(arena, n)))}


def reference_views(call: IndexCall) -> IndexViews:
    """The views a correct kernel produces for ``call`` (the reference's own outputs; also the harness's expected views
    for diagnosing a failing call)."""

    w = call.weights
    B = len(call.pasts)
    N = 8 * B
    matrix = ref.index_matrix(w["idx_wq"], w["idx_wq_scales"], w["idx_wk"], w["idx_wk_scales"])
    xq = xq_values(call)
    qk = (xq.double() @ matrix.double().T).float().bfloat16()
    ring = call.ring_before.clone()
    codes, scales = call.ki_codes_before.clone(), call.ki_scales_before.clone()
    images = torch.zeros(B, 9216, dtype=torch.uint8)
    for b, (past, rid) in enumerate(zip(call.pasts, call.rids)):
        q_rows, k_rows = ref.head_rows(qk[8 * b:8 * b + 8], w["idx_q_gamma"], w["idx_k_gamma"], call.rope, past)
        images[b] = ref.q_image(q_rows)
        up = ref.cache_update(ring[rid], k_rows, past, w["idx_compress_query"], call.block_table, rid)
        for s, row in up.ring_rows.items():
            ring[rid, s] = row
        if up.block is not None:
            codes[up.slot], scales[up.slot] = up.codes, up.scales
    ids = torch.full((N, ref.TOP_K), -1, dtype=torch.int32)
    records = torch.zeros(7, N, ref.SEL_RECORDS, 4, dtype=torch.int32)
    for b, (past, rid) in enumerate(zip(call.pasts, call.rids)):
        keys = ref.request_keys(ref.q_image_values(images[b]), codes, scales, call.block_table, rid, past)
        for t in range(8):
            sel = ref.expected_ids(keys, past, t, call.force_begin, call.force_end)
            ids[8 * b + t, :sel.numel()] = sel.to(torch.int32)
            records[:, 8 * b + t] = ref.selection_records(sel, ref.token_blocks(past, t), call.epoch)
    return IndexViews(qk=qk, q_images=images, ids=ids, records=records, ring_after=ring, ki_codes_after=codes,
                      ki_scales_after=scales, hist_rows=torch.zeros(1), group_rows=torch.zeros(1))


def key_to_score(keys: torch.Tensor) -> torch.Tensor:
    """FP32 scores from descending sort keys (uint32 values in int64): the inverse of ``desc_key``."""

    k = keys.long() & 0xFFFFFFFF
    bits = torch.where((k & 0x80000000) != 0, k & 0x7FFFFFFF, (~k) & 0xFFFFFFFF)
    bits = torch.where(bits >= 2 ** 31, bits - 2 ** 32, bits).to(torch.int32)
    return bits.view(torch.float32)


def score_report(kernel_keys: torch.Tensor, q_image: torch.Tensor, ki_codes: torch.Tensor, ki_scales: torch.Tensor,
                 block_table: torch.Tensor, rid: int, past: int) -> dict:
    """Compare visible pre-selection score keys exactly and report the maximum relative FP64 distance."""
    exact, keys = ref.request_scores(ref.q_image_values(q_image), ki_codes, ki_scales, block_table, rid, past)
    got = key_to_score(kernel_keys[:, :keys.shape[1]]).double()
    worst, beyond = 0.0, 0
    for t in range(8):
        visible = ref.token_blocks(past, t)
        e = exact[t, :visible]
        floor = float(e.abs().max()) * 2.0 ** -14
        r = (got[t, :visible] - e).abs() / e.abs().clamp_min(max(floor, 1e-300))
        worst = max(worst, float(r.max()))
        beyond += int((kernel_keys[t, :visible] != keys[t, :visible]).sum())
    return {"max_r": worst, "beyond": beyond, "pass": beyond == 0}
