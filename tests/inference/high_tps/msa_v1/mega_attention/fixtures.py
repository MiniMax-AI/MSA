"""Random TP4 decode operands of the mega Attention tests."""

import torch

from inference.high_tps.msa_v1.attention import (
    AttentionBuffers,
    AttentionCache,
    AttentionWeights,
    create_attention_plan,
    create_batch_attention_plan,
)

HIDDEN, ROWS, HEADS, HEAD_DIM, PAGE, TOPK = 6144, 8, 16, 128, 128, 16
CACHE_FIELDS = ("k", "v", "ki", "k_scale", "v_scale", "ki_scale")
# The indexer key path is replicated across the four TP ranks (the index key head is not sharded):
# the KI rows of the projection and their 128-row block of 128x4-swizzled scales, input_norm,
# ki_norm, the KI cache with its scales and both page tables are identical on every rank, as is
# layer_input (the ranks serve the same requests). The mega kernels' context-parallel indexer mode
# relies on it, so the fixtures draw these from a rank-independent generator.
KI_ROWS = (2432, 2560)
KI_SCALES = (19 * 128 * (HIDDEN // 32), 20 * 128 * (HIDDEN // 32))


def make_weights(device, generator):
    """Dense random MXFP8 weights with random UE8M0 scales (124..130) and random gammas."""

    def e4m3(shape, scale):
        return (torch.randn(shape, generator=generator, device=device) * scale).to(
            torch.float8_e4m3fn
        )

    def scales(count):
        return torch.randint(124, 131, (count,), generator=generator, device=device,
                             dtype=torch.uint8)

    def gamma(count):
        return (torch.randn(count, generator=generator, device=device) * 0.1).to(torch.bfloat16)

    return AttentionWeights(
        projection=e4m3((2560, HIDDEN), 0.02),
        projection_sf=scales(2560 * HIDDEN // 32),
        output_projection=e4m3((HIDDEN, 2048), 0.02),
        output_projection_sf=scales(HIDDEN * 2048 // 32),
        input_norm=gamma(HIDDEN),
        q_norm=gamma(HEAD_DIM),
        k_norm=gamma(HEAD_DIM),
        qi_norm=gamma(HEAD_DIM),
        ki_norm=gamma(HEAD_DIM),
        post_attention_norm=gamma(HIDDEN),
    )


def shared_seed(q_len, kv_lens, page_pad=0, salt=0):
    """A seed identical on every rank for a case, derived from its (rank-identical) parameters."""
    return (1000003 * salt + 9973 * q_len + 31 * page_pad
            + sum((i + 1) * kv for i, kv in enumerate(kv_lens))) % (2**31 - 1)


def replicate_indexer_key_path(weights, cache, layer_input, kv_lens, seed):
    """Overwrite the replicated indexer key path and layer_input in place from a rank-independent
    generator (`seed` identical on every rank), keeping the page tables' structure."""
    device = weights.projection.device
    generator = torch.Generator(device=device).manual_seed(seed)
    lo, hi = KI_ROWS
    weights.projection[lo:hi].copy_(
        (torch.randn((hi - lo, HIDDEN), generator=generator, device=device) * 0.02).to(torch.float8_e4m3fn))
    weights.projection_sf[KI_SCALES[0]:KI_SCALES[1]].copy_(torch.randint(
        124, 131, (KI_SCALES[1] - KI_SCALES[0],), generator=generator, device=device, dtype=torch.uint8))
    for gamma in (weights.input_norm, weights.ki_norm):
        gamma.copy_((torch.randn(gamma.numel(), generator=generator, device=device) * 0.1).to(torch.bfloat16))
    cache.ki.copy_(torch.randint(0, 256, tuple(cache.ki.shape), generator=generator, device=device,
                                 dtype=torch.uint8))
    cache.ki_scale.view(torch.uint8).copy_(
        (torch.rand(tuple(cache.ki_scale.shape), generator=generator, device=device) * 0.09 + 0.03)
        .to(torch.float8_e4m3fn).view(torch.uint8))
    if cache.indexer_page_table.dim() == 1:  # one request: a permutation of the pool's pages
        order = torch.randperm(cache.indexer_page_table.numel(), generator=generator,
                               device=device).to(torch.int32)
        cache.indexer_page_table.copy_(order)
        cache.kv_indices.copy_(order.view(cache.kv_indices.shape))
    else:  # several requests: disjoint page sets of one pool, padded with page 0
        pages = [(kv + PAGE - 1) // PAGE for kv in kv_lens]
        order = torch.randperm(sum(pages), generator=generator, device=device).to(torch.int32)
        table = torch.zeros_like(cache.kv_indices)
        base = 0
        for request, count in enumerate(pages):
            table[request, :count] = order[base:base + count]
            base += count
        cache.kv_indices.copy_(table)
        cache.indexer_page_table.copy_(table)
    layer_input.copy_((torch.randn(layer_input.shape, generator=generator, device=device) * 0.75)
                      .to(torch.bfloat16))


def indexer_key_path_digest(weights, cache, layer_input):
    """int64 [8] fingerprint of the replicated tensors, for a cross-rank equality check."""
    lo, hi = KI_ROWS
    parts = (weights.projection[lo:hi], weights.projection_sf[KI_SCALES[0]:KI_SCALES[1]],
             weights.input_norm, weights.ki_norm, cache.ki, cache.ki_scale, cache.kv_indices, layer_input)
    digest = []
    for part in parts:
        words = part.contiguous().view(torch.uint8).flatten().to(torch.int64)
        weight = torch.arange(words.numel(), device=words.device, dtype=torch.int64) % 65521 + 1
        digest.append(int((words * weight).sum()) % (2**62))
    return torch.tensor(digest, dtype=torch.int64)


def refill_weights(weights, generator):
    """Write new random contents into the existing weight storage."""
    fresh = make_weights(weights.projection.device, generator)
    for name in ("projection", "projection_sf", "output_projection", "output_projection_sf",
                 "input_norm", "q_norm", "k_norm", "qi_norm", "ki_norm", "post_attention_norm"):
        getattr(weights, name).copy_(getattr(fresh, name))


def make_cache(device, generator, kv_len, page_pad=0):
    """Random NVFP4 pages plus one spare page, random E4M3 scales and a random page permutation.

    ``page_pad`` > 0 gives every page tensor a page stride of the dense page bytes + page_pad.
    """
    pages = (kv_len + PAGE - 1) // PAGE + 1

    def paged(row_bytes, fill):
        storage = torch.empty((pages, 1, PAGE * row_bytes + page_pad), dtype=torch.uint8,
                              device=device)
        view = storage[:, :, : PAGE * row_bytes].view(pages, 1, PAGE, row_bytes)
        view.copy_(fill())
        return view

    def payload():
        return torch.randint(0, 256, (pages, 1, PAGE, 64), generator=generator, device=device,
                             dtype=torch.uint8)

    def scale():
        values = torch.rand((pages, 1, PAGE, 8), generator=generator, device=device) * 0.09 + 0.03
        return values.to(torch.float8_e4m3fn).view(torch.uint8)

    table = torch.randperm(pages - 1, generator=generator, device=device).to(torch.int32)
    return AttentionCache(
        k=paged(64, payload),
        v=paged(64, payload),
        ki=paged(64, payload),
        k_scale=paged(8, scale).view(torch.float8_e4m3fn),
        v_scale=paged(8, scale).view(torch.float8_e4m3fn),
        ki_scale=paged(8, scale).view(torch.float8_e4m3fn),
        kv_indices=table.view(1, -1).clone(),
        indexer_page_table=table.clone(),
    )


def backing(tensor):
    """The whole storage behind a cache component (page padding included), as flat bytes."""
    data = tensor.view(torch.uint8)
    return data.as_strided((data.untyped_storage().nbytes(),), (1,), 0)


def snapshot_cache(cache):
    return {name: backing(getattr(cache, name)).clone() for name in CACHE_FIELDS}


def restore_cache(cache, snapshot):
    for name, value in snapshot.items():
        backing(getattr(cache, name)).copy_(value)


def make_buffers(device, batch=1):
    """Outputs of a B-request call: 8 B physical rows, output scales in the 128x4 layout."""
    rows = ROWS * batch
    return AttentionBuffers(
        q=torch.empty((rows, HEADS, HEAD_DIM), dtype=torch.float8_e4m3fn, device=device),
        qi=torch.empty((rows, HEAD_DIM), dtype=torch.float8_e4m3fn, device=device),
        projection_data=torch.empty(rows * HIDDEN, dtype=torch.uint8, device=device),
        projection_scale=torch.empty(rows * (HIDDEN // 32), dtype=torch.uint8, device=device),
        projection_grid_epoch=torch.zeros(32, dtype=torch.int32, device=device),
        projection_special_partial=torch.empty(4 * 4 * rows * HEAD_DIM, dtype=torch.float32,
                                               device=device),
        projection_special_epochs=torch.zeros(128, dtype=torch.int32, device=device),
        kv_block_indexes=torch.full((rows, 1, TOPK), -1, dtype=torch.int32, device=device),
        output=torch.empty((rows, HEADS, HEAD_DIM), dtype=torch.float8_e4m3fn, device=device),
        output_scale=torch.empty(16 * 512 * ((rows + 127) // 128), dtype=torch.uint8,
                                 device=device),
        attention_residual=torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=device),
        post_attention_norm=torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=device),
    )


def rope_cache(device, rows):
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, device=device).float() / 64))
    angles = torch.arange(rows, device=device).float()[:, None] * inv_freq[None, :]
    return torch.cat((angles.cos(), angles.sin()), dim=-1).to(torch.bfloat16)


def slot_mapping_for(cache, kv_len, q_len, device):
    """Physical slots of the eight rows at positions kv_len - 8 .. kv_len - 1 (padding rows -1)."""
    logical = torch.arange(kv_len - ROWS, kv_len, dtype=torch.int64, device=device)
    logical[: ROWS - q_len] = -1
    physical = cache.kv_indices[0, logical.clamp_min(0) // PAGE].long()
    return torch.where(logical >= 0, physical * PAGE + logical % PAGE, -1)


def make_plan_info(kv_len, device):
    return create_attention_plan(
        torch.tensor([ROWS], dtype=torch.int32),
        torch.tensor([kv_len], dtype=torch.int32),
        topk=TOPK,
        device=device,
    )


def make_batch_cache(device, generator, kv_lens, page_pad=0):
    """One random NVFP4 page pool (plus one spare page) for B requests: request b's logical pages
    map to a disjoint random set of physical pages (row b of both page tables, padded with page 0
    beyond its length)."""
    pages = [(kv + PAGE - 1) // PAGE for kv in kv_lens]
    pool = make_cache(device, generator, sum(pages) * PAGE, page_pad)
    order = torch.randperm(sum(pages), generator=generator, device=device).to(torch.int32)
    table = torch.zeros((len(kv_lens), max(pages)), dtype=torch.int32, device=device)
    base = 0
    for request, count in enumerate(pages):
        table[request, :count] = order[base:base + count]
        base += count
    return AttentionCache(**{name: getattr(pool, name) for name in CACHE_FIELDS},
                          kv_indices=table, indexer_page_table=table.clone())


def batch_slot_mapping(cache, kv_lens, q_len, device):
    """Physical slots of every request's eight rows (positions kv - 8 .. kv - 1, padding rows -1)."""
    slots = []
    for request, kv_len in enumerate(kv_lens):
        logical = torch.arange(kv_len - ROWS, kv_len, dtype=torch.int64, device=device)
        logical[: ROWS - q_len] = -1
        physical = cache.kv_indices[request, logical.clamp_min(0) // PAGE].long()
        slots.append(torch.where(logical >= 0, physical * PAGE + logical % PAGE, -1))
    return torch.cat(slots)


def make_batch_plan_info(kv_lens, device):
    return create_batch_attention_plan(torch.tensor(kv_lens, dtype=torch.int32), device=device)
