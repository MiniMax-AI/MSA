"""Paged KV caches and the compact NVFP4 index cache, generated on the device.

Layouts follow the unified contract (byte strides, pages of 128 tokens):

* Q8KV8 KV: E4M3 ``[P, 128, 256]``, strides ``(page_stride, 256, 1)``.
* Q8KV4 KV: packed NVFP4 ``[P, 128, 128]`` uint8 ``(kv_page_stride, 128, 1)`` and
  E4M3 scales ``[P, 128, 16]`` ``(scale_page_stride, 16, 1)``, natural channel
  order, one scale per 16 channels.
* Index cache: packed E2M1 centers ``[P, 32, 64]`` uint8 (even channel in the low
  nibble) and either sglang's split scale order ``[P, 2, 32, 4]`` uint8 (row
  ``r``'s four scales of K step ``s`` at byte ``s * 128 + r * 4``) or the
  natural order ``[P, 32, 8]`` E4M3.

``layout="separate"`` gives every component its own contiguous pages (the
layout today's per-shape entries require); ``layout="sglang"`` packs the
components of one cache into one per-page row the way sglang's MSA page pools
do (``MSAPageLayout.pack``: component offsets and the row width rounded up to
128 bytes, so a cache of one component, the Q8KV8 KV, has contiguous pages);
``layout="shared_row"`` carves them out of one wider row with each component
starting 16 bytes after the previous one, so page strides exceed the component
size and component bases are only 16-byte aligned (the weakest alignment the
contract allows).

Pages outside the step's live set (free and scratch pages) hold finite random
data by default, like stale pages of a serving cache. Two strict modes put the
E4M3 NaN byte (``0x7F``) where a correct kernel must not let data reach the
output: ``stale="nan"`` in every page the step does not reference, and
``stale="nan_tail"`` additionally in the slots of each request's last page past
its KV length (attention tokens ``>= kv_len``, KV and scales; index-cache
center rows of blocks ``>= kv_len // 16``, i.e. beyond the last complete
block, whose centers are not written yet).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from tests.inference.msa_v2.unified.metadata import PAGE_SIZE, StepMetadata

E4M3 = torch.float8_e4m3fn
KV_FORMATS = ("q8kv8", "q8kv4")
SCALE_ORDERS = ("split", "natural")
COMPONENT_LAYOUTS = ("separate", "shared_row", "sglang")
COMPONENT_GAP_BYTES = 16
SGLANG_ROW_ALIGN = 128
STALE_FILLS = ("random", "nan", "nan_tail")
FREE_PAGE_BYTE = 0x7F
E4M3_MAX = 448.0

HEAD_DIM = 256
PACKED_HEAD_DIM = HEAD_DIM // 2
SCALE_GROUP = 16
KV_SCALES = HEAD_DIM // SCALE_GROUP
INDEX_HEADS = 16
INDEX_DIM = 128
CENTERS_PER_BLOCK = 4
INDEX_ROWS_PER_PAGE = PAGE_SIZE // 16 * CENTERS_PER_BLOCK
INDEX_PACKED_DIM = INDEX_DIM // 2
INDEX_SCALES = INDEX_DIM // SCALE_GROUP
SPLIT_K_STEPS = 2
_GENERATION_PAGES = 2048
_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def dequantize_nvfp4(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """FP32 values of the NVFP4 dequant contract.

    E2M1 nibble -> FP16, times the FP16 value of its E4M3 group scale, rounded
    once more to E4M3 with saturation (the operand the E4M3 MMA consumes).
    ``packed [..., D/2]`` uint8 and ``scale [..., D/16]`` E4M3.
    """

    lut = torch.tensor(
        _E2M1_VALUES + tuple(-v for v in _E2M1_VALUES),
        dtype=torch.float16,
        device=packed.device,
    )
    nibbles = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2).long()
    values = lut[nibbles].unflatten(-1, (-1, SCALE_GROUP))
    values = values * scale.to(torch.float16).unsqueeze(-1)
    values = values.float().clamp(-E4M3_MAX, E4M3_MAX).to(E4M3).float()
    return values.flatten(-2)


def decode_nvfp4(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Exact FP32 values of NVFP4 data: E2M1 nibble times its E4M3 group scale, no further rounding
    (the operands of the block-scaled FP4 MMA). ``packed [..., D/2]`` uint8, ``scale [..., D/16]`` E4M3."""

    lut = torch.tensor(_E2M1_VALUES + tuple(-v for v in _E2M1_VALUES), dtype=torch.float32, device=packed.device)
    nibbles = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2).long()
    values = lut[nibbles].unflatten(-1, (-1, SCALE_GROUP))
    return (values * scale.float().unsqueeze(-1)).flatten(-2)


# E2M1 rounding boundaries (midpoints of adjacent magnitudes); a tie rounds to the even code.
_E2M1_MIDPOINTS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


def _e2m1_codes(values: torch.Tensor) -> torch.Tensor:
    """``cvt.rn.satfinite.e2m1x2.f32`` per value: round to nearest, ties to the even code, saturate at 6 (NaN
    to +6, measured on GB300); returns sign-magnitude nibbles uint8."""

    magnitude = values.abs()
    midpoints = torch.tensor(_E2M1_MIDPOINTS, dtype=torch.float32, device=values.device)
    code = torch.bucketize(magnitude, midpoints, right=False)
    tie = (code < len(_E2M1_MIDPOINTS)) & (magnitude == midpoints[code.clamp(max=len(_E2M1_MIDPOINTS) - 1)])
    code = code + (tie & (code % 2 == 1)).long()
    code = torch.where(torch.isnan(values), 7, code)
    sign = torch.signbit(values) & ~torch.isnan(values)
    return (code | sign.long() * 8).to(torch.uint8)


def quantize_index_q_nvfp4(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """sglang's index-Q NVFP4 quantization (``_quantize_nvfp4`` with global scale 1) of ``q [..., 128]``.

    Per 16-value group: ``scale = E4M3_RN_sat(peak * rcp(6))``, codes ``E2M1_RN_sat(x * rcp(scale))`` (0 for
    an all-zero group). ``rcp.approx.ftz.f32`` returns the correctly rounded reciprocal of 6 and of every
    positive E4M3 value on GB300, so IEEE reciprocals reproduce it. Returns ``(packed [..., 64] uint8, scale
    [..., 8] E4M3)``, low nibble first.
    """

    x = q.float().unflatten(-1, (-1, SCALE_GROUP))
    peak = x.abs().amax(-1)
    rcp6 = torch.tensor(1.0 / 6.0, dtype=torch.float64).float().item()
    scale = (peak * rcp6).clamp(max=torch.finfo(E4M3).max).to(E4M3)
    inverse = torch.where(peak != 0, (1.0 / scale.double()).float(), torch.zeros_like(peak))
    codes = _e2m1_codes(x * inverse.unsqueeze(-1)).flatten(-2)
    return codes[..., 0::2] | (codes[..., 1::2] << 4), scale


def index_q_nvfp4_values(q: torch.Tensor) -> torch.Tensor:
    """FP32 values the block-scaled FP4 MMA multiplies for index Q ``q`` (BF16), per sglang's quantization."""

    return decode_nvfp4(*quantize_index_q_nvfp4(q))


def _carve(pages, components, layout, device):
    """Allocate ``{name: uint8 [pages, nbytes]}`` page views for ``components``."""

    if layout not in COMPONENT_LAYOUTS:
        raise ValueError(f"layout must be one of {COMPONENT_LAYOUTS}")
    if layout == "separate":
        views = {
            name: torch.full((pages, nbytes), FREE_PAGE_BYTE, dtype=torch.uint8, device=device)
            for name, nbytes in components
        }
        return views, tuple(views.values())
    if layout == "sglang":
        offsets, cursor = {}, 0
        for name, nbytes in components:
            offsets[name] = cursor
            cursor += -(-nbytes // SGLANG_ROW_ALIGN) * SGLANG_ROW_ALIGN
    else:
        offsets, cursor = {}, COMPONENT_GAP_BYTES
        for name, nbytes in components:
            offsets[name] = cursor
            cursor += -(-nbytes // COMPONENT_GAP_BYTES) * COMPONENT_GAP_BYTES + COMPONENT_GAP_BYTES
    storage = torch.full((pages, cursor), FREE_PAGE_BYTE, dtype=torch.uint8, device=device)
    views = {name: storage[:, offsets[name] : offsets[name] + n] for name, n in components}
    return views, (storage,)


def _write_pages(view: torch.Tensor, page_ids: torch.Tensor, make_chunk) -> None:
    """Fill ``view[page_ids]`` (uint8 page view) chunk by chunk with ``make_chunk(count)``."""

    for start in range(0, page_ids.numel(), _GENERATION_PAGES):
        ids = page_ids[start : start + _GENERATION_PAGES]
        view[ids] = make_chunk(ids.numel()).reshape(ids.numel(), *view.shape[1:])


def _filled_pages(step: StepMetadata, stale: str) -> torch.Tensor:
    """Pages that receive random data: live ones first, then (``random``) the rest."""

    if stale not in STALE_FILLS:
        raise ValueError(f"stale must be one of {STALE_FILLS}")
    live = step.live_page_ids
    if stale != "random":
        return live
    rest = torch.ones(step.num_pages, dtype=torch.bool)
    rest[live] = False
    return torch.cat((live, torch.nonzero(rest).flatten()))


def _random_e4m3(shape, generator, device, std):
    return torch.randn(shape, generator=generator, device=device).mul_(std).to(E4M3).view(torch.uint8)


@dataclass
class AttentionCache:
    """One layer's paged attention cache (views into ``storage``)."""

    kv_format: str
    kv: torch.Tensor
    kv_scale: torch.Tensor | None
    layout: str
    storage: tuple[torch.Tensor, ...]
    kv_std: float = 0.25

    @property
    def num_pages(self) -> int:
        return int(self.kv.shape[0])

    def fill_pages(self, page_ids: torch.Tensor, *, seed: int) -> None:
        """Write fresh random tokens into ``page_ids`` (e.g. pages a step grew into).

        Q8KV8 tokens are ``N(0, kv_std)`` rounded to E4M3. Q8KV4 packs uniform
        random E2M1 codes (both zero signs included) with E4M3 scales drawn
        from ``[0.025, 0.225)``, so every group has its own scale.
        """

        page_ids = page_ids.to(self.kv.device)
        device = self.kv.device
        generator = torch.Generator(device=device).manual_seed(seed)
        if self.kv_format == "q8kv8":
            _write_pages(
                self.kv.view(torch.uint8),
                page_ids,
                lambda n: _random_e4m3((n, PAGE_SIZE, HEAD_DIM), generator, device, self.kv_std),
            )
            return
        _write_pages(
            self.kv,
            page_ids,
            lambda n: torch.randint(
                0, 256, (n, PAGE_SIZE, PACKED_HEAD_DIM), generator=generator,
                dtype=torch.uint8, device=device,
            ),
        )
        _write_pages(
            self.kv_scale.view(torch.uint8),
            page_ids,
            lambda n: (
                torch.rand((n, PAGE_SIZE, KV_SCALES), generator=generator, device=device)
                .mul_(0.2)
                .add_(0.025)
                .to(E4M3)
                .view(torch.uint8)
            ),
        )

    def poison_tails(self, step: StepMetadata) -> None:
        """NaN in every token slot of a request's last page at or past its KV length."""

        for page, start in _page_tails(step, 1, PAGE_SIZE):
            self.kv.view(torch.uint8)[page, start:] = FREE_PAGE_BYTE
            if self.kv_scale is not None:
                self.kv_scale.view(torch.uint8)[page, start:] = FREE_PAGE_BYTE

    def is_contiguous(self) -> bool:
        return self.kv.is_contiguous() and (
            self.kv_scale is None or self.kv_scale.is_contiguous()
        )

    def tokens(self, page: torch.Tensor, token: torch.Tensor) -> torch.Tensor:
        """FP32 dequantized tokens ``[..., 256]`` at physical ``(page, token)``."""

        if self.kv_format == "q8kv8":
            return self.kv[page, token].float()
        return dequantize_nvfp4(self.kv[page, token], self.kv_scale[page, token])

    def legacy_paged(self):
        """``[P, 1, 128, D]`` views for today's paged entries (contiguous pages only)."""

        if not self.is_contiguous():
            return None
        kv = self.kv.unsqueeze(1)
        return kv, None if self.kv_scale is None else self.kv_scale.unsqueeze(1)

    def flat(self, step: StepMetadata, *, guard_tokens: int = 0):
        """Copy every request's tokens, in order, into flat ``[total_k, 1, D]`` caches.

        Flat KV is an input of today's prefill entries; the copy is test-side.
        ``guard_tokens`` NaN tokens follow the returned views in memory, so a
        read past ``total_k`` turns the output non-finite.
        """

        page, token = flat_token_index(step)
        views = []
        for source in (self.kv, self.kv_scale):
            if source is None:
                views.append(None)
                continue
            flat = torch.full(
                (step.total_kv + guard_tokens, 1, source.shape[-1]),
                FREE_PAGE_BYTE,
                dtype=torch.uint8,
                device=source.device,
            ).view(source.dtype)
            flat[: step.total_kv, 0] = source[page, token]
            views.append(flat[: step.total_kv])
        return views[0], views[1]


def _page_tails(step: StepMetadata, unit_tokens: int, units_per_page: int):
    """``(physical page, first stale unit)`` of every request's partially written last page.

    A unit is a token (attention) or a 16-token block (index centers); only
    complete units are written.
    """

    table = step.host_page_table()
    for b, kv_len in enumerate(step.kv_lens):
        written = kv_len // unit_tokens
        if written < (kv_len + PAGE_SIZE - 1) // PAGE_SIZE * units_per_page:
            yield int(table[b, written // units_per_page]), written % units_per_page


def flat_token_index(step: StepMetadata):
    """Physical ``(page, token)`` of every request's logical tokens, request-major."""

    device = step.page_table.device
    lengths = torch.tensor(step.kv_lens, device=device)
    request = torch.repeat_interleave(
        torch.arange(step.batch_size, device=device), lengths, output_size=step.total_kv
    )
    position = torch.arange(step.total_kv, device=device) - step.cu_seqlens_k[:-1].long()[request]
    page = step.page_table.long()[request, position // PAGE_SIZE]
    return page, position % PAGE_SIZE


def make_attention_cache(
    step: StepMetadata,
    kv_format: str,
    *,
    layout: str = "separate",
    seed: int = 0,
    kv_std: float = 0.25,
    stale: str = "random",
) -> AttentionCache:
    """Random paged attention KV over ``step``'s pool (see ``fill_pages``)."""

    if kv_format not in KV_FORMATS:
        raise ValueError(f"kv_format must be one of {KV_FORMATS}")
    device = step.page_table.device
    if kv_format == "q8kv8":
        views, storage = _carve(step.num_pages, (("kv", PAGE_SIZE * HEAD_DIM),), layout, device)
        kv = views["kv"].view(E4M3).unflatten(-1, (PAGE_SIZE, HEAD_DIM))
        scale = None
    else:
        views, storage = _carve(
            step.num_pages,
            (("kv", PAGE_SIZE * PACKED_HEAD_DIM), ("scale", PAGE_SIZE * KV_SCALES)),
            layout,
            device,
        )
        kv = views["kv"].unflatten(-1, (PAGE_SIZE, PACKED_HEAD_DIM))
        scale = views["scale"].view(E4M3).unflatten(-1, (PAGE_SIZE, KV_SCALES))
    cache = AttentionCache(kv_format, kv, scale, layout, storage, kv_std)
    cache.fill_pages(_filled_pages(step, stale), seed=seed)
    if stale == "nan_tail":
        cache.poison_tails(step)
    return cache


@dataclass
class IndexCache:
    """One layer's compact NVFP4 index cache (views into ``storage``)."""

    k_cache: torch.Tensor
    k_scale: torch.Tensor
    scale_order: str
    layout: str
    storage: tuple[torch.Tensor, ...]
    distribution: str = "gaussian"

    @property
    def num_pages(self) -> int:
        return int(self.k_cache.shape[0])

    def fill_pages(self, page_ids: torch.Tensor, *, seed: int) -> None:
        """Write fresh NVFP4 centers (quantized from ``distribution``) into ``page_ids``."""

        device = self.k_cache.device
        page_ids = page_ids.to(device)
        generator = torch.Generator(device=device).manual_seed(seed)
        scale_bytes = self.k_scale.view(torch.uint8)
        for start in range(0, page_ids.numel(), _GENERATION_PAGES):
            ids = page_ids[start : start + _GENERATION_PAGES]
            packed, scale = _index_centers(ids.numel(), self.distribution, generator, device)
            self.k_cache[ids] = packed.view(ids.numel(), INDEX_ROWS_PER_PAGE, INDEX_PACKED_DIM)
            scale = scale.view(torch.uint8)
            if self.scale_order == "split":
                scale = scale.view(-1, INDEX_ROWS_PER_PAGE, SPLIT_K_STEPS, 4).transpose(1, 2)
            scale_bytes[ids] = scale.contiguous()

    def poison_tails(self, step: StepMetadata) -> None:
        """NaN centers and scales for blocks past each request's last complete block."""

        rows_per_block = INDEX_ROWS_PER_PAGE // (PAGE_SIZE // 16)
        for page, block in _page_tails(step, 16, PAGE_SIZE // 16):
            row = block * rows_per_block
            self.k_cache[page, row:] = FREE_PAGE_BYTE
            if self.scale_order == "split":
                self.k_scale[page, :, row:] = FREE_PAGE_BYTE
            else:
                self.k_scale.view(torch.uint8)[page, row:] = FREE_PAGE_BYTE

    def natural_scale(self, page: torch.Tensor | None = None) -> torch.Tensor:
        """E4M3 scales ``[..., 32, 8]`` in natural order, decoded from the stored bytes."""

        stored = self.k_scale if page is None else self.k_scale[page]
        if self.scale_order == "natural":
            return stored
        # split[..., s, r, j] holds natural[..., r, s * 4 + j].
        return stored.transpose(-3, -2).flatten(-2).view(E4M3)

    def centers(self, page: torch.Tensor, *, exact: bool = False) -> torch.Tensor:
        """FP32 centers ``[..., 32, 128]`` of physical pages: the Q8KV4 dequant contract (re-rounded to E4M3),
        or with ``exact`` the NVFP4 values themselves (the Q4KV4 contract)."""

        decode = decode_nvfp4 if exact else dequantize_nvfp4
        return decode(self.k_cache[page], self.natural_scale(page))

    def legacy_paged(self, page_ids: torch.Tensor | None = None):
        """Contiguous ``[n, 1, 32, 64]`` / ``[n, 1, 32, 8]`` E4M3 pages for today's entry.

        ``page_ids`` gathers the given physical pages in order (logical page ``j``
        of a bs=1 request); without it the whole pool is returned, copied only
        when the stored layout is not already contiguous natural order.
        """

        if page_ids is None:
            page_ids = torch.arange(self.num_pages, device=self.k_cache.device)
            if self.scale_order == "natural" and self.k_cache.is_contiguous() and self.k_scale.is_contiguous():
                return self.k_cache.unsqueeze(1), self.k_scale.unsqueeze(1)
        k = self.k_cache[page_ids].unsqueeze(1).contiguous()
        s = self.natural_scale(page_ids).unsqueeze(1).contiguous()
        return k, s


def quantize_nvfp4(source):
    """E2M1 codes, one E4M3 scale (amax / 6) per 16 values; ties round toward zero."""
    grouped = source.float().reshape(*source.shape[:-1], 8, 16)
    amax = grouped.abs().amax(dim=-1)
    scale = torch.where(amax == 0, 1.0, amax / 6.0).to(torch.float8_e4m3fn).float()
    scale = torch.where(
        (amax != 0) & (scale == 0), torch.finfo(torch.float8_e4m3fn).tiny, scale
    )
    values = (grouped / scale[..., None]).reshape(source.shape)
    boundaries = torch.tensor(
        (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0),
        dtype=torch.float32,
        device=source.device,
    )
    code = torch.bucketize(values.abs(), boundaries, right=False).to(torch.uint8)
    code = code | ((values < 0).to(torch.uint8) * 8)
    return code[..., 0::2] | (code[..., 1::2] << 4), scale.to(torch.float8_e4m3fn)


def _index_centers(n, distribution, generator, device):
    rows = n * INDEX_ROWS_PER_PAGE
    if distribution == "gaussian":
        values = torch.randn((rows, INDEX_DIM), generator=generator, device=device)
    elif distribution == "clustered":
        # Few prototype directions: many blocks score almost alike, which
        # stresses exact tie handling of the top-128 selection.
        codebook = torch.randn((8, INDEX_DIM), generator=generator, device=device)
        pick = torch.randint(0, 8, (rows,), generator=generator, device=device)
        noise = torch.randn((rows, INDEX_DIM), generator=generator, device=device)
        values = codebook[pick] + 0.1 * noise
    else:
        raise ValueError("distribution must be gaussian or clustered")
    packed, scale = quantize_nvfp4(values.bfloat16().to(E4M3))
    return packed.view(n, -1), scale.view(n, INDEX_ROWS_PER_PAGE, INDEX_SCALES)


def make_index_cache(
    step: StepMetadata,
    *,
    scale_order: str = "split",
    layout: str = "separate",
    distribution: str = "gaussian",
    seed: int = 0,
    stale: str = "random",
) -> IndexCache:
    """Random compact index cache: four NVFP4 centers per 16-token block."""

    if scale_order not in SCALE_ORDERS:
        raise ValueError(f"scale_order must be one of {SCALE_ORDERS}")
    views, storage = _carve(
        step.num_pages,
        (
            ("k", INDEX_ROWS_PER_PAGE * INDEX_PACKED_DIM),
            ("scale", INDEX_ROWS_PER_PAGE * INDEX_SCALES),
        ),
        layout,
        step.page_table.device,
    )
    k_cache = views["k"].unflatten(-1, (INDEX_ROWS_PER_PAGE, INDEX_PACKED_DIM))
    if scale_order == "split":
        k_scale = views["scale"].unflatten(-1, (SPLIT_K_STEPS, INDEX_ROWS_PER_PAGE, 4))
    else:
        k_scale = views["scale"].view(E4M3).unflatten(-1, (INDEX_ROWS_PER_PAGE, INDEX_SCALES))
    cache = IndexCache(k_cache, k_scale, scale_order, layout, storage, distribution)
    cache.fill_pages(_filled_pages(step, stale), seed=seed)
    if stale == "nan_tail":
        cache.poison_tails(step)
    return cache


def make_attention_q(
    step: StepMetadata, *, seed: int = 0, q_std: float = 0.25, sharpen: float = 1.0
) -> torch.Tensor:
    """E4M3 attention Q ``[R, 128, 256]``; ``sharpen`` scales Q before rounding."""

    device = step.page_table.device
    generator = torch.Generator(device=device).manual_seed(seed)
    q = torch.randn((step.total_q, 128, HEAD_DIM), generator=generator, device=device)
    return q.mul_(q_std * sharpen).clamp_(-E4M3_MAX, E4M3_MAX).to(E4M3)


def make_index_q(step: StepMetadata, *, seed: int = 0, dtype: torch.dtype = E4M3) -> torch.Tensor:
    """Index Q ``[R, 16, 128]`` from standard-normal BF16 values: E4M3 (the Q8KV4 input) or the BF16 values
    themselves (the Q4KV4 input, quantized inside the op)."""

    device = step.page_table.device
    generator = torch.Generator(device=device).manual_seed(seed)
    q = torch.randn((step.total_q, INDEX_HEADS, INDEX_DIM), generator=generator, device=device)
    if dtype not in (E4M3, torch.bfloat16):
        raise ValueError("index Q is E4M3 or BF16")
    return q.bfloat16().to(dtype)


__all__ = [
    "AttentionCache",
    "COMPONENT_LAYOUTS",
    "IndexCache",
    "KV_FORMATS",
    "SCALE_ORDERS",
    "STALE_FILLS",
    "decode_nvfp4",
    "dequantize_nvfp4",
    "flat_token_index",
    "index_q_nvfp4_values",
    "make_attention_cache",
    "make_attention_q",
    "make_index_cache",
    "make_index_q",
    "quantize_index_q_nvfp4",
]
