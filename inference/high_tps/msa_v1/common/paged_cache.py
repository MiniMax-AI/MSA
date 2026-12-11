"""Layout check of the page-strided NVFP4 K/V/KI cache the decode kernels read."""

import torch

_CACHE_PAGE_ROWS = 128
_CACHE_DATA_ROW_BYTES = 64
_CACHE_SCALE_ROW_BYTES = 8
_TMA_MAX_STRIDE_BYTES = 1 << 40


def _validate_cache_component(
    tensor: torch.Tensor,
    name: str,
    pages: int,
    row_bytes: int,
    *,
    allow_3d: bool,
    alignment: int,
) -> None:
    if tensor.element_size() != 1:
        raise ValueError(f"{name} must use one-byte storage (uint8 or E4M3)")
    if tensor.ndim == 4 and tensor.shape[1] == 1:
        row_dim = 2
    elif allow_3d and tensor.ndim == 3:
        row_dim = 1
    else:
        shapes = f"[P, 1, 128, {row_bytes}]" + (
            f" or [P, 128, {row_bytes}]" if allow_3d else ""
        )
        raise ValueError(f"{name} must be {shapes}; got {tuple(tensor.shape)}")
    if (
        tensor.shape[0] != pages
        or tensor.shape[row_dim] != _CACHE_PAGE_ROWS
        or tensor.shape[row_dim + 1] != row_bytes
    ):
        raise ValueError(
            f"{name} must have {pages} pages of [128, {row_bytes}] bytes; "
            f"got {tuple(tensor.shape)}"
        )
    if tensor.stride(row_dim + 1) != 1 or tensor.stride(row_dim) != row_bytes:
        raise ValueError(
            f"{name} rows must be dense inside a page; got strides {tensor.stride()}"
        )
    page_stride = tensor.stride(0)
    dense_page_bytes = _CACHE_PAGE_ROWS * row_bytes
    if (
        page_stride < dense_page_bytes
        or page_stride % alignment != 0
        or page_stride >= _TMA_MAX_STRIDE_BYTES
    ):
        raise ValueError(
            f"{name} page stride must be a multiple of {alignment} bytes in "
            f"[{dense_page_bytes}, 2^40); got {page_stride}"
        )
    if tensor.data_ptr() % alignment != 0:
        raise ValueError(f"{name} must be {alignment}-byte aligned")


def validate_paged_cache(
    k: torch.Tensor,
    v: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    indexer_k: torch.Tensor,
    indexer_k_scale: torch.Tensor,
) -> None:
    """Check the page-strided NVFP4 cache layout consumed by the fused decode kernels.

    Every component holds ``P`` physical pages. ``k``/``v``/``indexer_k`` pages are
    ``[128, 64]`` packed E2M1 bytes and ``k_scale``/``v_scale``/``indexer_k_scale``
    pages are ``[128, 8]`` E4M3 bytes; rows are dense inside a page. ``stride(0)``
    is the page stride in bytes: at least the dense page size (8192 B for data,
    1024 B for scales), below 2^40, and a multiple of 16 bytes. ``k`` and ``v``
    are read through the packed-FP4 TMA type, so their page stride and base
    address must be multiples of 32 bytes; every other component needs 16-byte
    alignment. Each component may be a view into a larger per-page slab and may
    use its own page stride. Dense tensors satisfy this contract.
    """

    if not isinstance(k, torch.Tensor) or k.ndim != 4:
        raise ValueError("k must be a 4-D [P, 1, 128, 64] uint8 cache")
    pages = k.shape[0]
    if not k.is_cuda or not 1 <= pages <= (1 << 31) - 1:
        raise ValueError("k must be CUDA storage with 1..INT_MAX physical pages")
    for tensor, name, row_bytes, allow_3d, alignment in (
        (k, "k", _CACHE_DATA_ROW_BYTES, False, 32),
        (v, "v", _CACHE_DATA_ROW_BYTES, False, 32),
        (k_scale, "k_scale", _CACHE_SCALE_ROW_BYTES, False, 16),
        (v_scale, "v_scale", _CACHE_SCALE_ROW_BYTES, False, 16),
        (indexer_k, "indexer_k", _CACHE_DATA_ROW_BYTES, True, 16),
        (indexer_k_scale, "indexer_k_scale", _CACHE_SCALE_ROW_BYTES, True, 16),
    ):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a tensor")
        allowed = (torch.uint8, torch.float8_e4m3fn) if "scale" in name else (torch.uint8,)
        if tensor.device != k.device or tensor.dtype not in allowed:
            raise ValueError(f"{name} must use {allowed} storage on {k.device}")
        _validate_cache_component(
            tensor, name, pages, row_bytes, allow_3d=allow_3d, alignment=alignment
        )
