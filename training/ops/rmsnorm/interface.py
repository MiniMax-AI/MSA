"""Public RMSNorm API: validation, die-local launch planning and compile cache of the CuTe DSL kernels."""

from __future__ import annotations

import struct
from typing import Optional

import torch
from cutlass import BFloat16, Float32, Int32, Int64

from ops.common import die_queue
from ops.rmsnorm import rmsnorm_bwd as backward_kernels
from ops.rmsnorm import rmsnorm_fwd as forward_kernels

MAX_HIDDEN_SIZE = 8192
HIDDEN_SIZE_MULTIPLE = 8
_VECTOR_ELEMS = forward_kernels.VECTOR_ELEMS
_BACKWARD_VECTOR_ELEMS = backward_kernels.VECTOR_ELEMS
_PARTIAL_VECTOR_ELEMS = backward_kernels.PARTIAL_VECTOR_ELEMS
_REDUCE_COLUMN_VECTORS = 32


def _fp32(value: float) -> float:
    """``value`` rounded to the nearest FP32 number."""
    return struct.unpack("f", struct.pack("f", value))[0]


def _check_hidden_size(hidden_size: int) -> None:
    if not isinstance(hidden_size, int) or isinstance(hidden_size, bool):
        raise TypeError("hidden_size must be an int")
    if not HIDDEN_SIZE_MULTIPLE <= hidden_size <= MAX_HIDDEN_SIZE or hidden_size % HIDDEN_SIZE_MULTIPLE:
        raise ValueError(
            f"hidden_size must be a multiple of {HIDDEN_SIZE_MULTIPLE} in "
            f"[{HIDDEN_SIZE_MULTIPLE}, {MAX_HIDDEN_SIZE}], got {hidden_size}"
        )


class RMSNormWorkspace:
    """Caller-owned workspace of the RMSNorm kernels for one hidden size on one device.

    Holds the die-queue state (:class:`ops.common.die_queue.DieQueueWorkspace`) and the FP32 dgamma partial sums of
    the backward (one row per backward CTA). Reusable for any number of calls on one stream, CUDA Graph replays
    included; calls that may run concurrently (different streams) need different workspaces. Construct it outside
    CUDA Graph capture.

    Args:
        hidden_size: number of features H.
        device: CUDA device (default: the current device).
        sm_table: optional SM-to-domain table forwarded to ``DieQueueWorkspace``.
    """

    def __init__(self, hidden_size: int, device=None, *, sm_table: Optional[torch.Tensor] = None):
        _check_hidden_size(hidden_size)
        self.queues = die_queue.DieQueueWorkspace(device, sm_table=sm_table)
        self.device = self.queues.device
        self.hidden_size = hidden_size
        self.forward_ctas = self.queues.sm_count * forward_kernels.CTAS_PER_SM
        self.backward_ctas = self.queues.sm_count * backward_kernels.CTAS_PER_SM
        self.dgamma_partials = torch.empty(
            (self.backward_ctas, hidden_size), dtype=torch.float32, device=self.device
        )


def _check_workspace(workspace: RMSNormWorkspace, hidden_size: int) -> None:
    if not isinstance(workspace, RMSNormWorkspace):
        raise TypeError("workspace must be an RMSNormWorkspace")
    if workspace.hidden_size != hidden_size:
        raise ValueError(f"the workspace is for hidden size {workspace.hidden_size}, the weight has {hidden_size}")


def _check_matrix(tensor: torch.Tensor, name: str, workspace: RMSNormWorkspace) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    workspace.queues.check_device(tensor, name)
    if tensor.dtype != torch.bfloat16:
        raise TypeError(f"{name} must be BF16, got {tensor.dtype}")
    if tensor.dim() < 1 or tensor.shape[-1] != workspace.hidden_size:
        raise ValueError(f"{name} must have shape [..., {workspace.hidden_size}], got {tuple(tensor.shape)}")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    if tensor.data_ptr() % 16:
        raise ValueError(f"{name} must have 16-byte aligned storage")


def _check_weight(weight: torch.Tensor, workspace: RMSNormWorkspace) -> None:
    if not isinstance(weight, torch.Tensor):
        raise TypeError("weight must be a torch.Tensor")
    _check_workspace(workspace, weight.numel())
    if weight.dim() != 1:
        raise ValueError(f"weight must be 1-D, got shape {tuple(weight.shape)}")
    _check_matrix(weight, "weight", workspace)


def _check_deterministic(deterministic: bool) -> None:
    if not isinstance(deterministic, bool):
        raise TypeError(f"deterministic must be a bool, got {type(deterministic).__name__}")


def _backward_workers(queues: die_queue.RowQueues, backward_ctas: int) -> tuple[int, int]:
    """Split ``backward_ctas`` partial slots between the two domain queues proportionally to their tickets."""
    t0, t1 = queues.tickets_0, queues.tickets_1
    if t0 == 0:
        return 0, backward_ctas
    if t1 == 0:
        return backward_ctas, 0
    raw = (backward_ctas * t0 + (t0 + t1) // 2) // (t0 + t1)
    w0 = min(max(raw, max(1, backward_ctas - t1)), min(t0, backward_ctas - 1))
    return w0, backward_ctas - w0


def _forward_kernel(capability: tuple[int, int], hidden_size: int, zero_centered_gamma: bool):
    def build():
        return (
            forward_kernels.RMSNormForward(hidden_size, zero_centered_gamma),
            die_queue.fake_vectors(BFloat16, _VECTOR_ELEMS),
            die_queue.fake_vectors(BFloat16, _VECTOR_ELEMS),
            die_queue.fake_vectors(BFloat16, _VECTOR_ELEMS),
            die_queue.fake_flat(Float32, assumed_align=4),
            die_queue.fake_flat(Int32, die_queue.SM_TABLE_SIZE),
            die_queue.fake_flat(Int32, die_queue.COUNTER_WORDS),
            Float32(0.0),
            Float32(0.0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int32(0),
            Int32(0),
            Int32(0),
            Int32(0),
            Int32(0),
            Int32(0),
            die_queue.fake_stream(),
        )

    return die_queue.compile_cached(("rmsnorm_fwd", capability, hidden_size, zero_centered_gamma), build)


def _backward_kernel(
    capability: tuple[int, int], hidden_size: int, zero_centered_gamma: bool, deterministic: bool = False
):
    def build():
        return (
            backward_kernels.RMSNormBackward(hidden_size, zero_centered_gamma, deterministic),
            die_queue.fake_vectors(BFloat16, _BACKWARD_VECTOR_ELEMS),
            die_queue.fake_vectors(BFloat16, _BACKWARD_VECTOR_ELEMS),
            die_queue.fake_flat(Float32, assumed_align=4),
            die_queue.fake_vectors(BFloat16, _BACKWARD_VECTOR_ELEMS),
            die_queue.fake_vectors(BFloat16, _BACKWARD_VECTOR_ELEMS),
            die_queue.fake_vectors(Float32, _PARTIAL_VECTOR_ELEMS),
            die_queue.fake_flat(Int32, die_queue.SM_TABLE_SIZE),
            die_queue.fake_flat(Int32, die_queue.COUNTER_WORDS),
            Float32(0.0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int32(0),
            Int32(0),
            Int32(0),
            Int32(0),
            Int32(0),
            Int32(0),
            Int32(0),
            Int32(0),
            die_queue.fake_stream(),
        )

    return die_queue.compile_cached(
        ("rmsnorm_bwd", capability, hidden_size, zero_centered_gamma, deterministic), build
    )


def _dgamma_reduce_kernel(capability: tuple[int, int]):
    def build():
        return (
            backward_kernels.RMSNormDgammaReduce(),
            die_queue.fake_vectors(Float32, _PARTIAL_VECTOR_ELEMS),
            die_queue.fake_vectors(BFloat16, _PARTIAL_VECTOR_ELEMS, assumed_align=8),
            Int32(0),
            Int32(0),
            die_queue.fake_stream(),
        )

    return die_queue.compile_cached(("rmsnorm_dgamma_reduce", capability), build)


def rmsnorm_fwd(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    zero_centered_gamma: bool = False,
    *,
    workspace: RMSNormWorkspace,
) -> tuple[torch.Tensor, torch.Tensor]:
    """RMSNorm forward over the last dimension.

    Args:
        x: BF16 ``[..., H]``, contiguous, 16-byte aligned, on the workspace's device.
        weight: BF16 ``[H]`` (gamma), contiguous, 16-byte aligned.
        eps: added to the mean square (rounded to FP32).
        zero_centered_gamma: scale by ``weight + 1`` instead of ``weight``.
        workspace: an :class:`RMSNormWorkspace` for ``H`` on the same device.

    Returns:
        ``(z, rstd)``: BF16 ``z`` with the shape of ``x`` and FP32 ``rstd = 1 / sqrt(mean(x**2) + eps)`` of shape
        ``x.shape[:-1]``. New tensors from the current allocator (die-striped inside a ``DieStripedPool``).
    """
    _check_weight(weight, workspace)
    _check_matrix(x, "x", workspace)
    hidden_size = workspace.hidden_size
    rows = x.numel() // hidden_size
    z = torch.empty_like(x)
    rstd = torch.empty(x.shape[:-1], dtype=torch.float32, device=x.device)
    if rows == 0:
        return z, rstd
    queues = die_queue.plan_row_queues(x.view(rows, hidden_size), z.view(rows, hidden_size))
    with die_queue.device_context(x.device):
        kernel = _forward_kernel(workspace.queues.capability, hidden_size, bool(zero_centered_gamma))
        kernel(
            x.view(-1, _VECTOR_ELEMS),
            weight.view(-1, _VECTOR_ELEMS),
            z.view(-1, _VECTOR_ELEMS),
            rstd.view(rows),
            workspace.queues.sm_table,
            workspace.queues.counters,
            _fp32(float(eps)),
            _fp32(1.0 / hidden_size),
            queues.offset_bytes,
            queues.stripe_bytes,
            queues.row_bytes,
            queues.tickets_0,
            queues.tickets_1,
            queues.first_stripe_0,
            queues.first_stripe_1,
            queues.tickets_per_stripe,
            die_queue.grid_size(queues, workspace.forward_ctas),
        )
    return z, rstd


def rmsnorm_bwd(
    dz: torch.Tensor,
    x: torch.Tensor,
    rstd: torch.Tensor,
    weight: torch.Tensor,
    zero_centered_gamma: bool = False,
    *,
    workspace: RMSNormWorkspace,
    deterministic: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """RMSNorm backward.

    Args:
        dz: BF16 gradient of ``z``, same shape as ``x``, contiguous, 16-byte aligned.
        x: the forward input.
        rstd: FP32 ``rstd`` of the forward, shape ``x.shape[:-1]``, contiguous.
        weight: the forward weight.
        zero_centered_gamma: as in the forward.
        workspace: an :class:`RMSNormWorkspace` for ``H``; its dgamma partial sums are overwritten.
        deterministic: when ``True``, assign fixed strided ticket sets to partial rows so ``dgamma`` is
            bitwise identical across runs and SM schedules.

    Returns:
        ``(dx, dgamma)``: BF16 ``dx`` with the shape of ``x`` and BF16 ``dgamma`` of shape ``[H]`` (FP32 sums,
        rounded once).
    """
    _check_deterministic(deterministic)
    _check_weight(weight, workspace)
    _check_matrix(x, "x", workspace)
    _check_matrix(dz, "dz", workspace)
    if dz.shape != x.shape:
        raise ValueError(f"dz has shape {tuple(dz.shape)}, x has {tuple(x.shape)}")
    if not isinstance(rstd, torch.Tensor):
        raise TypeError("rstd must be a torch.Tensor")
    workspace.queues.check_device(rstd, "rstd")
    if rstd.dtype != torch.float32 or rstd.shape != x.shape[:-1] or not rstd.is_contiguous():
        raise ValueError(f"rstd must be a contiguous FP32 tensor of shape {tuple(x.shape[:-1])}")
    hidden_size = workspace.hidden_size
    rows = x.numel() // hidden_size
    dx = torch.empty_like(x)
    dgamma = torch.empty(hidden_size, dtype=torch.bfloat16, device=x.device)
    if rows == 0:
        dgamma.zero_()
        return dx, dgamma
    queues = die_queue.plan_row_queues(
        x.view(rows, hidden_size), dx.view(rows, hidden_size), striped=not deterministic
    )
    capability = workspace.queues.capability
    column_vectors = hidden_size // _PARTIAL_VECTOR_ELEMS
    backward_ctas = die_queue.grid_size(queues, workspace.backward_ctas)
    workers_0, workers_1 = _backward_workers(queues, backward_ctas) if deterministic else (0, 0)
    with die_queue.device_context(x.device):
        backward = _backward_kernel(capability, hidden_size, bool(zero_centered_gamma), deterministic)
        reduce = _dgamma_reduce_kernel(capability)
        backward(
            dz.view(-1, _BACKWARD_VECTOR_ELEMS),
            x.view(-1, _BACKWARD_VECTOR_ELEMS),
            rstd.view(rows),
            weight.view(-1, _BACKWARD_VECTOR_ELEMS),
            dx.view(-1, _BACKWARD_VECTOR_ELEMS),
            workspace.dgamma_partials.view(-1, _PARTIAL_VECTOR_ELEMS),
            workspace.queues.sm_table,
            workspace.queues.counters,
            _fp32(1.0 / hidden_size),
            queues.offset_bytes,
            queues.stripe_bytes,
            queues.row_bytes,
            queues.tickets_0,
            queues.tickets_1,
            queues.first_stripe_0,
            queues.first_stripe_1,
            queues.tickets_per_stripe,
            workers_0,
            workers_1,
            backward_ctas,
        )
        reduce(
            workspace.dgamma_partials.view(-1, _PARTIAL_VECTOR_ELEMS),
            dgamma.view(-1, _PARTIAL_VECTOR_ELEMS),
            backward_ctas,
            -(-column_vectors // _REDUCE_COLUMN_VECTORS),
        )
    return dx, dgamma


class _RMSNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps, zero_centered_gamma, workspace, deterministic):
        z, rstd = rmsnorm_fwd(x, weight, eps, zero_centered_gamma, workspace=workspace)
        ctx.save_for_backward(x, rstd, weight)
        ctx.zero_centered_gamma = zero_centered_gamma
        ctx.workspace = workspace
        ctx.deterministic = deterministic
        return z

    @staticmethod
    def backward(ctx, dz):
        x, rstd, weight = ctx.saved_tensors
        if not dz.is_contiguous() or dz.data_ptr() % 16:
            # Autograd may deliver a strided or offset gradient view; the kernel takes dense aligned rows.
            dz = dz.clone(memory_format=torch.contiguous_format)
        dx, dgamma = rmsnorm_bwd(
            dz,
            x,
            rstd,
            weight,
            ctx.zero_centered_gamma,
            workspace=ctx.workspace,
            deterministic=ctx.deterministic,
        )
        return dx, dgamma, None, None, None, None


def rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-5,
    zero_centered_gamma: bool = False,
    *,
    workspace: RMSNormWorkspace,
    deterministic: bool = False,
) -> torch.Tensor:
    """Differentiable RMSNorm: ``rmsnorm_fwd`` in the forward, ``rmsnorm_bwd`` for the gradients of ``x`` and
    ``weight``. A non-contiguous or misaligned incoming gradient is copied into dense rows first."""
    _check_deterministic(deterministic)
    return _RMSNormFunction.apply(x, weight, eps, zero_centered_gamma, workspace, deterministic)


class RMSNorm(torch.nn.Module):
    """RMSNorm module over the last dimension with a BF16 weight and its own :class:`RMSNormWorkspace`.

    The weight starts at ones (zeros with ``zero_centered_gamma``). The workspace is created on the weight's CUDA
    device at construction, or at the first forward when the module was built on another device; run one forward
    before capturing the module in a CUDA Graph.
    """

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-5,
        zero_centered_gamma: bool = False,
        *,
        device=None,
        deterministic: bool = False,
    ):
        super().__init__()
        _check_hidden_size(hidden_size)
        _check_deterministic(deterministic)
        self.hidden_size = hidden_size
        self.eps = eps
        self.zero_centered_gamma = zero_centered_gamma
        self.deterministic = deterministic
        self.weight = torch.nn.Parameter(torch.empty(hidden_size, dtype=torch.bfloat16, device=device))
        self.reset_parameters()
        self._workspace = (
            RMSNormWorkspace(hidden_size, self.weight.device) if self.weight.device.type == "cuda" else None
        )

    def reset_parameters(self) -> None:
        with torch.no_grad():
            if self.zero_centered_gamma:
                self.weight.zero_()
            else:
                self.weight.fill_(1.0)

    @property
    def workspace(self) -> RMSNormWorkspace:
        """The workspace on the weight's device (created on first use after a device change)."""
        if self._workspace is None or self._workspace.device != self.weight.device:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("run the module once outside CUDA Graph capture to create its workspace")
            self._workspace = RMSNormWorkspace(self.hidden_size, self.weight.device)
        return self._workspace

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rmsnorm(
            x,
            self.weight,
            self.eps,
            self.zero_centered_gamma,
            workspace=self.workspace,
            deterministic=self.deterministic,
        )

    def extra_repr(self) -> str:
        extra = f"{self.hidden_size}, eps={self.eps}, zero_centered_gamma={self.zero_centered_gamma}"
        if self.deterministic:
            extra += ", deterministic=True"
        return extra
