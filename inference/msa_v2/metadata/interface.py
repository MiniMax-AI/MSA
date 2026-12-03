"""Host entry points and compilation for ragged request metadata."""

from typing import Optional

from cutlass import Int32
import cutlass.cute as cute
import torch

from inference.msa_v2.common.aot_cache import compile_or_load
from .ragged_preprocess import _PrepareRaggedMetadata

try:
    import tvm_ffi
except ImportError:  # pragma: no cover
    tvm_ffi = None

_PREPARE_RAGGED_METADATA_CACHE: dict[tuple, object] = {}


def _compile_prepare_ragged_metadata(device: torch.device):
    device = torch.device(device)
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    capability = torch.cuda.get_device_capability(device)
    codegen_key = ("msa_v2_prepare_ragged_metadata_v1", capability)
    runtime_key = (device.index, codegen_key)
    compiled = _PREPARE_RAGGED_METADATA_CACHE.get(runtime_key)
    if compiled is None:

        def _do_compile():
            fake_1d = lambda: cute.runtime.make_fake_compact_tensor(  # noqa: E731
                Int32,
                (cute.sym_int64(divisibility=1),),
                stride_order=(0,),
                assumed_align=4,
            )
            kernel = _PrepareRaggedMetadata()
            fake_stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            return cute.compile(
                kernel,
                fake_1d(),
                fake_1d(),
                fake_1d(),
                fake_1d(),
                fake_1d(),
                fake_1d(),
                Int32(1),
                Int32(0),
                Int32(0),
                Int32(0),
                fake_stream,
                options="--enable-tvm-ffi",
            )

        with torch.cuda.device(device):
            compiled = compile_or_load(
                codegen_key,
                _do_compile,
                log_prefix="msa_v2_prepare_ragged_metadata",
            )
        _PREPARE_RAGGED_METADATA_CACHE[runtime_key] = compiled
    return compiled


def _as_i32_1d(
    tensor: torch.Tensor,
    *,
    name: str,
    device: torch.device,
    expected_len: Optional[int] = None,
) -> torch.Tensor:
    if (
        not isinstance(tensor, torch.Tensor)
        or tensor.device != device
        or tensor.dim() != 1
    ):
        raise ValueError(f"{name} must be a 1-D CUDA tensor on {device}")
    if tensor.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"{name} must have dtype int32 or int64, got {tensor.dtype}")
    if expected_len is not None and int(tensor.shape[0]) != expected_len:
        raise ValueError(
            f"{name} must have shape ({expected_len},), got {tuple(tensor.shape)}"
        )
    if tensor.dtype != torch.int32:
        return tensor.to(torch.int32).contiguous()
    return tensor if tensor.is_contiguous() else tensor.contiguous()


def launch_prepare_ragged_metadata(
    q_lens: torch.Tensor,
    *,
    seq_lens: Optional[torch.Tensor] = None,
    prefix_lens: Optional[torch.Tensor] = None,
    num_reqs: Optional[torch.Tensor] = None,
    out_cu_seqlens_q: torch.Tensor,
    out_seq_lens: torch.Tensor,
    out_prefix_lens: Optional[torch.Tensor] = None,
) -> None:
    """Populate ``out_cu_seqlens_q [B + 1]``, ``out_seq_lens [B]`` (and optional ``out_prefix_lens [B]``) on device."""
    if (seq_lens is None) == (prefix_lens is None):
        raise ValueError("pass exactly one of seq_lens and prefix_lens")
    if (
        not isinstance(q_lens, torch.Tensor)
        or not q_lens.is_cuda
        or q_lens.dim() != 1
        or q_lens.numel() < 1
    ):
        raise ValueError("q_lens must be a non-empty 1-D CUDA tensor")
    device = q_lens.device
    batch = int(q_lens.shape[0])
    q_i32 = _as_i32_1d(q_lens, name="q_lens", device=device, expected_len=batch)
    base_is_prefix = prefix_lens is not None
    base_i32 = _as_i32_1d(
        prefix_lens if base_is_prefix else seq_lens,  # type: ignore[arg-type]
        name="prefix_lens" if base_is_prefix else "seq_lens",
        device=device,
        expected_len=batch,
    )
    has_num_reqs = num_reqs is not None
    if has_num_reqs:
        num_reqs_i32 = _as_i32_1d(num_reqs, name="num_reqs", device=device)
        if num_reqs_i32.numel() < 1:
            raise ValueError("num_reqs must contain at least one element")
    else:
        num_reqs_i32 = q_i32
    for name, out, expected in (
        ("out_cu_seqlens_q", out_cu_seqlens_q, (batch + 1,)),
        ("out_seq_lens", out_seq_lens, (batch,)),
    ):
        if (
            not isinstance(out, torch.Tensor)
            or out.device != device
            or out.dtype != torch.int32
            or tuple(out.shape) != expected
            or not out.is_contiguous()
        ):
            raise ValueError(
                f"{name} must be a contiguous int32 {expected} tensor on {device}"
            )
    write_prefix = out_prefix_lens is not None
    if write_prefix:
        if (
            not isinstance(out_prefix_lens, torch.Tensor)
            or out_prefix_lens.device != device
            or out_prefix_lens.dtype != torch.int32
            or tuple(out_prefix_lens.shape) != (batch,)
            or not out_prefix_lens.is_contiguous()
        ):
            raise ValueError(
                f"out_prefix_lens must be a contiguous int32 ({batch},) tensor on {device}"
            )
        prefix_arg = out_prefix_lens
    else:
        prefix_arg = out_seq_lens
    compiled = _compile_prepare_ragged_metadata(device)
    with torch.cuda.device(device):
        if tvm_ffi is None:
            compiled(
                q_i32,
                base_i32,
                num_reqs_i32,
                out_cu_seqlens_q,
                out_seq_lens,
                prefix_arg,
                Int32(batch),
                Int32(1 if base_is_prefix else 0),
                Int32(1 if has_num_reqs else 0),
                Int32(1 if write_prefix else 0),
            )
        else:
            with tvm_ffi.use_torch_stream():
                compiled(
                    q_i32,
                    base_i32,
                    num_reqs_i32,
                    out_cu_seqlens_q,
                    out_seq_lens,
                    prefix_arg,
                    Int32(batch),
                    Int32(1 if base_is_prefix else 0),
                    Int32(1 if has_num_reqs else 0),
                    Int32(1 if write_prefix else 0),
                )


def prepare_ragged_metadata(
    q_lens: torch.Tensor,
    *,
    seq_lens: Optional[torch.Tensor] = None,
    prefix_lens: Optional[torch.Tensor] = None,
    num_reqs: Optional[torch.Tensor] = None,
    out_cu_seqlens_q: Optional[torch.Tensor] = None,
    out_seq_lens: Optional[torch.Tensor] = None,
    out_prefix_lens: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build ``(cu_seqlens_q [B + 1], seq_lens [B], prefix_lens [B])`` on device without host sync."""
    if (
        not isinstance(q_lens, torch.Tensor)
        or not q_lens.is_cuda
        or q_lens.dim() != 1
        or q_lens.numel() < 1
    ):
        raise ValueError("q_lens must be a non-empty 1-D CUDA tensor")
    batch = int(q_lens.shape[0])
    device = q_lens.device
    if out_cu_seqlens_q is None:
        out_cu_seqlens_q = torch.empty((batch + 1,), dtype=torch.int32, device=device)
    if out_seq_lens is None:
        out_seq_lens = torch.empty((batch,), dtype=torch.int32, device=device)
    if out_prefix_lens is None:
        out_prefix_lens = torch.empty((batch,), dtype=torch.int32, device=device)
    launch_prepare_ragged_metadata(
        q_lens,
        seq_lens=seq_lens,
        prefix_lens=prefix_lens,
        num_reqs=num_reqs,
        out_cu_seqlens_q=out_cu_seqlens_q,
        out_seq_lens=out_seq_lens,
        out_prefix_lens=out_prefix_lens,
    )
    return out_cu_seqlens_q, out_seq_lens, out_prefix_lens


def check_cu_seqlens_q(cu_seqlens_q: torch.Tensor) -> list[int]:
    """Validate host ``cu_seqlens_q`` and return the per-request query lengths."""

    if (
        not isinstance(cu_seqlens_q, torch.Tensor)
        or cu_seqlens_q.device.type != "cpu"
        or cu_seqlens_q.dtype != torch.int32
        or cu_seqlens_q.dim() != 1
        or cu_seqlens_q.numel() < 2
    ):
        raise ValueError("cu_seqlens_q must be a 1-D int32 CPU tensor of B + 1 offsets")
    offsets = cu_seqlens_q.tolist()
    if offsets[0] != 0 or any(b < a for a, b in zip(offsets, offsets[1:])):
        raise ValueError("cu_seqlens_q must start at 0 and be non-decreasing")
    return [b - a for a, b in zip(offsets, offsets[1:])]
