"""Private attention preprocessing entry points and compiled-artifact caches."""

from dataclasses import dataclass
from typing import Optional

from cutlass import BFloat16, Float8E4M3FN, Int32
import cutlass.cute as cute
import torch

from inference.msa_v2.common.aot_cache import compile_or_load
from inference.msa_v2.attention._runtime import (
    HEAD_DIM,
    SPARSE_BLOCK_SIZE,
    TOPK_CAPACITY,
    _require,
)
from .q_cast import _CastBf16ToE4m3
from .topk_pack import _PackRowSlotTopk
from .row_metadata import _RefreshRaggedRows

try:
    import tvm_ffi
except ImportError:  # pragma: no cover
    tvm_ffi = None

_CAST_BF16_E4M3_CACHE: dict[tuple, object] = {}
_PACK_ROW_SLOT_TOPK_CACHE: dict[tuple, object] = {}
_REFRESH_RAGGED_ROWS_CACHE: dict[tuple, object] = {}


def _compile_cast_bf16_to_e4m3(device: torch.device):
    device = torch.device(device)
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    capability = torch.cuda.get_device_capability(device)
    use_pdl = capability[0] >= 9
    codegen_key = ("msa_v2_cast_bf16_to_e4m3_v2", capability, use_pdl)
    runtime_key = (device.index, codegen_key)
    compiled = _CAST_BF16_E4M3_CACHE.get(runtime_key)
    if compiled is None:

        def _do_compile():
            n_elems = cute.sym_int64(divisibility=8)
            fake_src = cute.runtime.make_fake_compact_tensor(
                BFloat16, (n_elems,), stride_order=(0,), assumed_align=16
            )
            fake_dst = cute.runtime.make_fake_compact_tensor(
                Float8E4M3FN, (n_elems,), stride_order=(0,), assumed_align=16
            )
            kernel = _CastBf16ToE4m3(use_pdl=use_pdl)
            fake_stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            return cute.compile(
                kernel,
                fake_src,
                fake_dst,
                Int32(1),
                fake_stream,
                options="--enable-tvm-ffi",
            )

        with torch.cuda.device(device):
            compiled = compile_or_load(
                codegen_key,
                _do_compile,
                log_prefix="msa_v2_cast_bf16_to_e4m3",
            )
        _CAST_BF16_E4M3_CACHE[runtime_key] = compiled
    return compiled


def _compile_pack_row_slot_topk(device: torch.device):
    device = torch.device(device)
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    capability = torch.cuda.get_device_capability(device)
    use_pdl = capability[0] >= 9
    codegen_key = ("msa_v2_pack_row_slot_topk_v2", capability, use_pdl)
    runtime_key = (device.index, codegen_key)
    compiled = _PACK_ROW_SLOT_TOPK_CACHE.get(runtime_key)
    if compiled is None:

        def _do_compile():
            fake_1d = lambda: cute.runtime.make_fake_compact_tensor(  # noqa: E731
                Int32,
                (cute.sym_int64(divisibility=1),),
                stride_order=(0,),
                assumed_align=4,
            )
            kernel = _PackRowSlotTopk(use_pdl=use_pdl)
            fake_stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            return cute.compile(
                kernel,
                fake_1d(),
                fake_1d(),
                fake_1d(),
                fake_1d(),
                fake_1d(),
                Int32(1),
                Int32(TOPK_CAPACITY),
                Int32(0),
                fake_stream,
                options="--enable-tvm-ffi",
            )

        with torch.cuda.device(device):
            compiled = compile_or_load(
                codegen_key,
                _do_compile,
                log_prefix="msa_v2_pack_row_slot_topk",
            )
        _PACK_ROW_SLOT_TOPK_CACHE[runtime_key] = compiled
    return compiled


def alloc_aligned_e4m3_q(
    rows: int, q_heads: int, device: torch.device, alignment: int = 128
) -> torch.Tensor:
    """Allocate a contiguous ``[rows, q_heads, HEAD_DIM]`` E4M3 buffer aligned to ``alignment`` bytes."""
    if rows <= 0:
        return torch.empty(
            (0, q_heads, HEAD_DIM), dtype=torch.float8_e4m3fn, device=device
        )
    out = torch.empty(
        (rows, q_heads, HEAD_DIM), dtype=torch.float8_e4m3fn, device=device
    )
    if out.data_ptr() % alignment == 0:
        return out
    total = rows * q_heads * HEAD_DIM
    raw = torch.empty(total + alignment, dtype=torch.uint8, device=device)
    pad = (-raw.data_ptr()) % alignment
    return (
        raw[pad : pad + total].view(torch.float8_e4m3fn).view(rows, q_heads, HEAD_DIM)
    )


def cast_bf16_q_to_e4m3(q_bf16: torch.Tensor, out_fp8: torch.Tensor) -> torch.Tensor:
    """Convert contiguous ``[rows, H, 256]`` BF16 Q into ``out_fp8`` in place."""
    rows = int(q_bf16.shape[0])
    if rows == 0:
        return out_fp8[:0]
    _require(
        q_bf16.is_contiguous() and q_bf16.data_ptr() % 16 == 0,
        "BF16 q must be contiguous and 16-byte aligned",
    )
    target = out_fp8[:rows]
    compiled = _compile_cast_bf16_to_e4m3(q_bf16.device)
    num_vecs = Int32(q_bf16.numel() // 8)
    with torch.cuda.device(q_bf16.device):
        if tvm_ffi is None:
            compiled(q_bf16.view(-1), target.view(-1), num_vecs)
        else:
            with tvm_ffi.use_torch_stream():
                compiled(q_bf16.view(-1), target.view(-1), num_vecs)
    return target


def pack_row_slot_topk(
    slot_block_ids: torch.Tensor,
    row_seq_lens: Optional[torch.Tensor],
    topk_out: torch.Tensor,
    lengths_out: torch.Tensor,
    local_valid_out: torch.Tensor,
) -> None:
    """Compact ``slot_block_ids [rows, 128]`` into ``topk_out [rows, 128]`` and ``lengths_out [rows]``."""
    rows = int(slot_block_ids.shape[0])
    if rows == 0:
        return
    row_stride = int(slot_block_ids.stride(0))
    _require(
        row_stride >= TOPK_CAPACITY and int(slot_block_ids.stride(1)) == 1,
        f"slot_block_ids must have stride (row_stride >= {TOPK_CAPACITY}, 1), got {tuple(slot_block_ids.stride())}",
    )
    flat_slots = torch.as_strided(
        slot_block_ids,
        ((rows - 1) * row_stride + TOPK_CAPACITY,),
        (1,),
        slot_block_ids.storage_offset(),
    )
    has_seq = row_seq_lens is not None
    seq_arg = row_seq_lens.view(-1) if has_seq else lengths_out.view(-1)
    compiled = _compile_pack_row_slot_topk(slot_block_ids.device)
    with torch.cuda.device(slot_block_ids.device):
        if tvm_ffi is None:
            compiled(
                flat_slots,
                seq_arg,
                topk_out.view(-1),
                lengths_out.view(-1),
                local_valid_out.view(-1),
                Int32(rows),
                Int32(row_stride),
                Int32(1 if has_seq else 0),
            )
        else:
            with tvm_ffi.use_torch_stream():
                compiled(
                    flat_slots,
                    seq_arg,
                    topk_out.view(-1),
                    lengths_out.view(-1),
                    local_valid_out.view(-1),
                    Int32(rows),
                    Int32(row_stride),
                    Int32(1 if has_seq else 0),
                )


def _compile_refresh_ragged_rows(device: torch.device):
    device = torch.device(device)
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    capability = torch.cuda.get_device_capability(device)
    codegen_key = ("msa_v2_refresh_ragged_rows_v1", capability)
    runtime_key = (device.index, codegen_key)
    compiled = _REFRESH_RAGGED_ROWS_CACHE.get(runtime_key)
    if compiled is None:

        def _do_compile():
            cu_len = cute.sym_int64(divisibility=1)
            batch = cute.sym_int64(divisibility=1)
            rows = cute.sym_int64(divisibility=1)
            fake_1d = lambda n: cute.runtime.make_fake_compact_tensor(  # noqa: E731
                Int32, (n,), stride_order=(0,), assumed_align=4
            )
            kernel = _RefreshRaggedRows()
            fake_stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            return cute.compile(
                kernel,
                fake_1d(cu_len),
                fake_1d(batch),
                fake_1d(rows),
                fake_1d(rows),
                fake_1d(rows),
                fake_1d(rows),
                fake_1d(rows),
                Int32(1),
                Int32(1),
                fake_stream,
                options="--enable-tvm-ffi",
            )

        with torch.cuda.device(device):
            compiled = compile_or_load(
                codegen_key,
                _do_compile,
                log_prefix="msa_v2_refresh_ragged_rows",
            )
        _REFRESH_RAGGED_ROWS_CACHE[runtime_key] = compiled
    return compiled


@dataclass
class RowMetadata:
    """Plan-owned row arrays (device int32 ``[R]`` each, ``R = cu_seqlens_q[-1]``)."""

    q_lens: tuple
    row_request: torch.Tensor
    row_offset_from_end: torch.Tensor
    row_kv_len: torch.Tensor
    row_local_valid: torch.Tensor
    row_visible_blocks: torch.Tensor
    batch_size: Optional[int] = None

    @property
    def num_rows(self) -> int:
        return int(self.row_request.numel())

    @classmethod
    def allocate(cls, q_lens, device: torch.device) -> "RowMetadata":
        rows = sum(q_lens)
        request = torch.repeat_interleave(
            torch.arange(len(q_lens), dtype=torch.int32),
            torch.tensor(q_lens, dtype=torch.int64),
        )
        # Distance of each row from its request's last query row: pos is
        # seq_lens[b] - 1 - offset.
        offset = (
            torch.cat(
                [torch.arange(q - 1, -1, -1, dtype=torch.int32) for q in q_lens if q]
            )
            if rows
            else torch.empty(0, dtype=torch.int32)
        )
        empty = lambda: torch.empty(rows, dtype=torch.int32, device=device)  # noqa: E731
        # Pinned + non_blocking: a blocking upload drains the stream at every new
        # serving prefill layout.
        upload = lambda t: t.pin_memory().to(device, non_blocking=True)  # noqa: E731
        return cls(
            q_lens=tuple(q_lens),
            row_request=upload(request),
            row_offset_from_end=upload(offset),
            row_kv_len=empty(),
            row_local_valid=empty(),
            row_visible_blocks=empty(),
            batch_size=len(q_lens),
        )

    @classmethod
    def allocate_ragged(
        cls, batch_size: int, max_rows: int, device: torch.device
    ) -> "RowMetadata":
        if (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, int)
            or batch_size <= 0
        ):
            raise ValueError("batch_size must be a positive integer")
        if isinstance(max_rows, bool) or not isinstance(max_rows, int) or max_rows < 0:
            raise ValueError("max_rows must be a nonnegative integer")
        if max_rows:
            _compile_refresh_ragged_rows(device)
        zeros = lambda: torch.zeros(max_rows, dtype=torch.int32, device=device)  # noqa: E731
        ones = lambda: torch.ones(max_rows, dtype=torch.int32, device=device)  # noqa: E731
        return cls(
            q_lens=(),
            row_request=zeros(),
            row_offset_from_end=zeros(),
            row_kv_len=ones(),
            row_local_valid=ones(),
            row_visible_blocks=zeros(),
            batch_size=batch_size,
        )

    def refresh(self, seq_lens: torch.Tensor) -> None:
        """Recompute the position-derived arrays from device ``seq_lens``."""

        if not self.num_rows:
            return
        kv_len = self.row_kv_len
        torch.index_select(seq_lens, 0, self.row_request, out=kv_len)
        kv_len.sub_(self.row_offset_from_end)
        # pos = kv_len - 1; local block valid tokens = pos % 16 + 1; visible
        # blocks = pos // 16 + 1.
        torch.sub(kv_len, 1, out=self.row_local_valid)
        torch.floor_divide(
            self.row_local_valid, SPARSE_BLOCK_SIZE, out=self.row_visible_blocks
        )
        self.row_visible_blocks.add_(1)
        self.row_local_valid.remainder_(SPARSE_BLOCK_SIZE).add_(1)

    def refresh_ragged(
        self, cu_seqlens_q: torch.Tensor, seq_lens: torch.Tensor
    ) -> None:
        """Recompute row ownership and causal bounds from device ``cu_seqlens_q`` and ``seq_lens``."""

        if self.batch_size is None:
            raise RuntimeError("RowMetadata was not initialized with a batch size")
        device = self.row_request.device
        for name, tensor, expected in (
            ("cu_seqlens_q", cu_seqlens_q, (self.batch_size + 1,)),
            ("seq_lens", seq_lens, (self.batch_size,)),
        ):
            if (
                not isinstance(tensor, torch.Tensor)
                or tensor.device != device
                or tensor.dtype != torch.int32
                or tuple(tensor.shape) != expected
                or not tensor.is_contiguous()
            ):
                raise ValueError(
                    f"{name} must be a contiguous int32 {expected} tensor on {device}"
                )
        if not self.num_rows:
            return
        compiled = _compile_refresh_ragged_rows(device)
        with torch.cuda.device(device):
            if tvm_ffi is None:
                compiled(
                    cu_seqlens_q,
                    seq_lens,
                    self.row_request,
                    self.row_offset_from_end,
                    self.row_kv_len,
                    self.row_local_valid,
                    self.row_visible_blocks,
                    Int32(self.batch_size),
                    Int32(self.num_rows),
                )
            else:
                with tvm_ffi.use_torch_stream():
                    compiled(
                        cu_seqlens_q,
                        seq_lens,
                        self.row_request,
                        self.row_offset_from_end,
                        self.row_kv_len,
                        self.row_local_valid,
                        self.row_visible_blocks,
                        Int32(self.batch_size),
                        Int32(self.num_rows),
                    )
