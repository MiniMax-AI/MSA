"""Public interface of the die-aware GEMMs: argument validation, architecture dispatch and the caller-owned objects
that hold the plans and workspaces."""

from __future__ import annotations

import itertools
from typing import NamedTuple, Optional, Sequence

import torch

from ops.common import locality

from . import jit
from .gemm_sm100 import KIND_DGRAD, KIND_WGRAD, WGRAD_OWNERSHIP, Bf16GemmPlanner, Mxfp8GemmPlanner, ceil_div
from .grouped_gemm_sm100 import (
    GROUP_MAX,
    MAX_GROUP_M_TILES,
    NVFP4_K_TILE,
    Nvfp4ExpertDgradPlanner,
    Nvfp4GroupedFpropPlanner,
)

_SUPPORTED_CAPABILITIES = ((10, 0), (10, 3))
_MAX_EXTENT = (1 << 31) - 1025
_BF16 = torch.bfloat16
_FP32 = torch.float32
_E4M3_DTYPES = (torch.uint8, torch.float8_e4m3fn)
_E8M0_DTYPES = (torch.uint8, torch.float8_e8m0fnu)
_MXFP8_K_MULTIPLE = 128
_FP4_DTYPES = tuple(d for d in (torch.uint8, getattr(torch, "float4_e2m1fn_x2", None)) if d is not None)
_E4M3_SCALE_DTYPES = (torch.uint8, torch.float8_e4m3fn)


class Nvfp4Tensor(NamedTuple):
    """The row-wise NVFP4 storage of a matrix [rows, K] as Transformer Engine keeps it.

    data: [rows, K / 2] bytes, two E2M1 codes per byte (low nibble = even column); ``torch.uint8`` (or
    ``torch.float4_e2m1fn_x2``). scale: E4M3 scales of 16 consecutive elements of a row, compact row-major
    ``[>= rows, >= K / 16]`` (``torch.uint8`` or ``torch.float8_e4m3fn``). amax: fp32 CUDA tensor; one value (the
    per-tensor amax), or one per row where an operation documents it. e4m3_max: the largest E4M3 scale of the recipe,
    448 or 256."""

    data: torch.Tensor
    scale: torch.Tensor
    amax: torch.Tensor
    e4m3_max: int = 448


def _resolve_device(device) -> torch.device:
    if device is None:
        device = torch.device("cuda", torch.cuda.current_device())
    elif isinstance(device, int):
        device = torch.device("cuda", device)
    else:
        device = torch.device(device)
    if device.type != "cuda":
        raise ValueError(f"device must be a CUDA device, got {device}")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    capability = torch.cuda.get_device_capability(device)
    if capability not in _SUPPORTED_CAPABILITIES:
        raise RuntimeError(
            f"the die-aware GEMMs require an SM100 or SM103 GPU; {device} has SM{capability[0]}{capability[1]}"
        )
    return device


def _domain_table(device: torch.device, sm_table: Optional[torch.Tensor]) -> tuple[torch.Tensor, int]:
    """(SM-to-domain table, SMs of domain 1) of an object: the device's table, or the caller's int32[256] table of
    0 / 1 entries (an all-zero table plans every call without domain preference)."""
    if sm_table is None:
        sm_table = locality.sm_domain_table(device)
    elif not isinstance(sm_table, torch.Tensor) or sm_table.dtype != torch.int32 \
            or tuple(sm_table.shape) != (locality.SM_TABLE_SIZE,):
        raise ValueError(f"sm_table must be an int32 tensor of shape [{locality.SM_TABLE_SIZE}]")
    elif sm_table.device != device or not sm_table.is_contiguous():
        raise ValueError(f"sm_table must be a contiguous tensor on {device}")
    entries = sm_table.tolist()
    if any(d not in (0, 1) for d in entries):
        raise ValueError("sm_table entries must be 0 or 1")
    n_sms = torch.cuda.get_device_properties(device).multi_processor_count
    return sm_table, sum(entries[:n_sms])


def _check_matrix(t, name: str, dtype: torch.dtype, device: torch.device) -> None:
    if not isinstance(t, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(t).__name__}")
    if t.device != device:
        raise ValueError(f"{name} must be on {device}, got {t.device}")
    if t.dtype != dtype:
        raise TypeError(f"{name} must have dtype {dtype}, got {t.dtype}")
    if t.dim() != 2 or t.stride(1) != 1:
        raise ValueError(
            f"{name} must be a 2-D tensor with contiguous rows, got shape {tuple(t.shape)} stride {t.stride()}"
        )
    if t.data_ptr() % 16 or (t.stride(0) * t.element_size()) % 16 or t.stride(0) < t.shape[1]:
        raise ValueError(
            f"{name} rows must be 16-byte aligned and must not overlap (shape {tuple(t.shape)}, stride {t.stride(0)} "
            f"elements, address {t.data_ptr():#x})"
        )


def _byte_range(t: torch.Tensor) -> tuple[int, int]:
    begin = t.data_ptr()
    if t.numel() == 0:
        return begin, begin
    return begin, begin + ((t.shape[0] - 1) * t.stride(0) + t.shape[1]) * t.element_size()


def _check_no_overlap(out: torch.Tensor, name: str, inputs) -> None:
    lo, hi = _byte_range(out)
    for other_name, t in inputs:
        o_lo, o_hi = _byte_range(t)
        if lo < o_hi and o_lo < hi:
            raise ValueError(f"{name} must not overlap {other_name}")


def _check_dgrad_overlaps(grad_input: torch.Tensor, workspace: torch.Tensor, workspace_elems: int, grad_outputs,
                          weights) -> None:
    """grad_input and the used workspace span must not overlap each other, the dY tensors or the weight storage."""
    gi_lo, gi_hi = _byte_range(grad_input)
    ws_lo = workspace.data_ptr()
    ws_hi = ws_lo + workspace_elems * workspace.element_size()
    if gi_lo < ws_hi and ws_lo < gi_hi:
        raise ValueError("grad_input must not overlap workspace")
    tensors = list(grad_outputs)
    for w in weights:
        tensors += (w.data, w.scale)
    for index, t in enumerate(tensors):
        lo = t.data_ptr()
        rows = t.size(0)
        hi = lo + (((rows - 1) * t.stride(0) + t.size(1)) * t.element_size() if rows else 0)
        if (lo < gi_hi and gi_lo < hi) or (lo < ws_hi and ws_lo < hi):
            if index < len(grad_outputs):
                name = "grad_output"
            else:
                e, part = divmod(index - len(grad_outputs), 2)
                name = f"weights[{e}].{('data', 'scale')[part]}"
            target = "grad_input" if (lo < gi_hi and gi_lo < hi) else "workspace"
            raise ValueError(f"{target} must not overlap {name}")


def _check_current_device(device: torch.device) -> None:
    if torch.cuda.current_device() != device.index:
        raise RuntimeError(
            f"the current CUDA device is {torch.cuda.current_device()}, this object belongs to {device}; "
            "select it with torch.cuda.device"
        )


class DieAwareGemm:
    """Die-aware dense GEMMs of a linear layer on one CUDA device: the BF16 backward products (``dgrad``,
    ``wgrad``) and the MXFP8 forward product (``mxfp8_fprop``).

    The object owns the SM-to-die table of the device, the plans (one per call shape and operand placement, at most
    ``plan_cache_size`` of them, least recently used first out) with their workspaces, and one K-split scratch
    buffer. Calls are enqueued on the current stream without host synchronisation. Calls through one object must be
    ordered on the GPU (one stream, or streams ordered with events): they share the scratch buffer and the plans'
    claim counters. A call can be captured into a CUDA Graph after the same call (shapes and tensors) has run once
    outside the capture; the plans used by a graph stay alive with the object.

    ``sm_table``: optional int32[256] CUDA tensor on ``device`` mapping SM ids to locality domains 0 / 1 (default:
    ``ops.common.locality.sm_domain_table(device)``); an all-zero table plans every call without domain preference.

    ``dgrad`` / ``wgrad`` plan each call in C++ and pass the plan to the kernel as a launch parameter (no device plan,
    no host-to-device copy, no per-call allocation); a plan that does not fit the launch parameters falls back to the
    cached device plan. ``wgrad_ownership``: ``"ksplit"`` (each die reduce-adds a partial over its own tokens),
    ``"mowner"`` (each die owns the main_grad rows it holds and sums all tokens) or ``"auto"`` (choose by operand sizes, placement and
    plan capacity). ``deterministic``: when ``True``, ``wgrad`` and ``wgrad_many``
    disable K-split tail cuts and combine two-die ``"ksplit"`` partials in fixed die order before a single reduce-add,
    giving bitwise-identical outputs across runs and SM schedules.
    """

    def __init__(
        self,
        device=None,
        *,
        plan_cache_size: int = 1024,
        sm_table: Optional[torch.Tensor] = None,
        wgrad_ownership: str = "ksplit",
        deterministic: bool = False,
    ):
        if not isinstance(plan_cache_size, int) or plan_cache_size < 1:
            raise ValueError(f"plan_cache_size must be a positive int, got {plan_cache_size!r}")
        if wgrad_ownership not in WGRAD_OWNERSHIP:
            raise ValueError(f"wgrad_ownership must be one of {', '.join(WGRAD_OWNERSHIP)}, got {wgrad_ownership!r}")
        if not isinstance(deterministic, bool):
            raise TypeError(f"deterministic must be a bool, got {type(deterministic).__name__}")
        self.device = _resolve_device(device)
        self.deterministic = deterministic
        extension = jit.load_extension(self.device)
        self._sm_table, sms_die1 = _domain_table(self.device, sm_table)
        self._bf16 = Bf16GemmPlanner(extension, self.device, self._sm_table, sms_die1, plan_cache_size)
        self._bf16.wgrad_ownership = WGRAD_OWNERSHIP[wgrad_ownership]
        self._bf16.deterministic = deterministic
        self._mxfp8 = Mxfp8GemmPlanner(
            extension, self.device, self._sm_table, sms_die1, self._bf16.l2_bytes, plan_cache_size
        )
        torch.cuda.current_stream(self.device).synchronize()  # the SM table is in place for every stream

    def dgrad(self, weight: torch.Tensor, grad_output: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        """``out[T, K_in] = grad_output[T, N_out] @ weight[N_out, K_in]`` in BF16 (fp32 accumulation, one rounding).

        All three tensors are 2-D BF16 CUDA tensors on the object's device with contiguous, 16-byte aligned rows;
        ``N_out >= 1`` and ``K_in`` a positive multiple of 8. ``out`` is overwritten and must not overlap the
        inputs. ``T == 0`` launches nothing."""

        _check_current_device(self.device)
        for name, t in (("weight", weight), ("grad_output", grad_output), ("out", out)):
            _check_matrix(t, name, _BF16, self.device)
        T, n_out = grad_output.shape
        k_in = weight.shape[1]
        if weight.shape[0] != n_out or tuple(out.shape) != (T, k_in):
            raise ValueError(
                f"dgrad shapes do not match: grad_output {tuple(grad_output.shape)}, weight {tuple(weight.shape)}, "
                f"out {tuple(out.shape)}"
            )
        _check_extents(T, n_out, k_in)
        _check_no_overlap(out, "out", (("weight", weight), ("grad_output", grad_output)))
        if T == 0:
            return out
        if self._bf16.launch_planned(KIND_DGRAD, grad_output, weight, out, (grad_output, out, out)):
            return out
        key, plan = self._bf16.plan_dgrad(weight, grad_output, out)
        self._bf16.launch(KIND_DGRAD, grad_output, weight, out, key, plan)
        return out

    def wgrad(
        self, input: torch.Tensor, grad_output: torch.Tensor, main_grad: torch.Tensor, *, accumulate: bool = True
    ) -> torch.Tensor:
        """``main_grad[N_out, K_in] += grad_output[T, N_out]^T @ input[T, K_in]`` (``=`` with ``accumulate=False``).

        ``input`` and ``grad_output`` are BF16, ``main_grad`` is fp32; all are 2-D CUDA tensors on the object's
        device with contiguous, 16-byte aligned rows; ``N_out >= 1`` and ``K_in`` a positive multiple of 8.
        ``main_grad`` must not overlap the inputs. Each partial sum is added to ``main_grad`` in fp32 by the GPU's
        reduce-add; the order of these additions is not fixed. ``accumulate=False`` zeroes ``main_grad`` on the
        stream first (also when ``T == 0``)."""

        _check_current_device(self.device)
        if not isinstance(accumulate, bool):
            raise TypeError(f"accumulate must be a bool, got {type(accumulate).__name__}")
        _check_matrix(input, "input", _BF16, self.device)
        _check_matrix(grad_output, "grad_output", _BF16, self.device)
        _check_matrix(main_grad, "main_grad", _FP32, self.device)
        T, n_out = grad_output.shape
        k_in = input.shape[1]
        if input.shape[0] != T or tuple(main_grad.shape) != (n_out, k_in):
            raise ValueError(
                f"wgrad shapes do not match: input {tuple(input.shape)}, grad_output {tuple(grad_output.shape)}, "
                f"main_grad {tuple(main_grad.shape)}"
            )
        _check_extents(T, n_out, k_in)
        _check_no_overlap(main_grad, "main_grad", (("input", input), ("grad_output", grad_output)))
        if T == 0:
            if not accumulate:
                main_grad.zero_()
            return main_grad
        if self._bf16.launch_planned(
            KIND_WGRAD, grad_output, input, main_grad, (grad_output, input, main_grad), zero_c=not accumulate
        ):
            return main_grad
        key, plan = self._bf16.plan_wgrad(input, grad_output, main_grad)
        if not accumulate:
            main_grad.zero_()
        self._bf16.launch(KIND_WGRAD, grad_output, input, main_grad, key, plan)
        return main_grad

    def wgrad_many(
        self,
        inputs: Sequence[torch.Tensor],
        grad_outputs: Sequence[torch.Tensor],
        main_grads: Sequence[torch.Tensor],
        *,
        accumulate: bool = True,
        streams: Optional[Sequence[torch.cuda.Stream]] = None,
        workspaces: Optional[Sequence[torch.Tensor]] = None,
    ) -> Sequence[torch.Tensor]:
        """``main_grads[e] (+)= grad_outputs[e]^T @ inputs[e]`` for every e, planned and launched in one C++ call.

        The operands follow ``wgrad`` (shapes, dtypes, alignment and overlaps are validated before the first launch).
        ``streams[e]``: the stream of call e (default: the current stream for all); calls on different streams need
        different ``workspaces`` (the claim counters of a ``DieAwareGemm``'s planner, ``ws_for``), and a stream's
        launches must not overlap the other launches that use its workspace. The caller orders the streams with the
        surrounding work and records the operands on them. ``accumulate=False`` zeroes each main_grad on its stream
        first."""

        _check_current_device(self.device)
        if not isinstance(accumulate, bool):
            raise TypeError(f"accumulate must be a bool, got {type(accumulate).__name__}")
        n = len(inputs)
        if len(grad_outputs) != n or len(main_grads) != n:
            raise ValueError("wgrad_many needs one grad_output and one main_grad per input")
        if n == 0:
            return main_grads
        bf16 = self._bf16
        current = torch.cuda.current_stream(self.device)
        if streams is None:
            streams = [current] * n
        if workspaces is None:
            if any(s.cuda_stream != streams[0].cuda_stream for s in streams):
                raise ValueError("calls on different streams need one workspace per call")
            workspaces = [bf16.ws_for(streams[0])] * n
        if len(streams) != n or len(workspaces) != n:
            raise ValueError("wgrad_many needs one stream and one workspace per call")
        for e, (x, dy, mg) in enumerate(zip(inputs, grad_outputs, main_grads)):
            _check_matrix(x, f"inputs[{e}]", _BF16, self.device)
            _check_matrix(dy, f"grad_outputs[{e}]", _BF16, self.device)
            _check_matrix(mg, f"main_grads[{e}]", _FP32, self.device)
            T, n_out = dy.shape
            k_in = x.shape[1]
            if x.shape[0] != T or tuple(mg.shape) != (n_out, k_in):
                raise ValueError(
                    f"wgrad shapes do not match at {e}: input {tuple(x.shape)}, grad_output {tuple(dy.shape)}, "
                    f"main_grad {tuple(mg.shape)}"
                )
            _check_extents(T, n_out, k_in)
            _check_no_overlap(mg, f"main_grads[{e}]", ((f"inputs[{e}]", x), (f"grad_outputs[{e}]", dy)))
        placements = []
        for x, dy, mg in zip(inputs, grad_outputs, main_grads):
            placements.extend(bf16.placement(dy, x, mg))
        capturing = torch.cuda.is_current_stream_capturing()
        stream_slots: dict[int, int] = {}
        rep_streams: dict[int, Optional[torch.cuda.Stream]] = {}
        for s in streams:
            slot = stream_slots.setdefault(s.cuda_stream, len(stream_slots))
            if slot not in rep_streams:
                rep_streams[slot] = None if capturing and s.cuda_stream == current.cuda_stream else s
        stream_ids = [s.cuda_stream for s in streams]
        scratches = [bf16.peek_scratch(stream_slots[sid], rep_streams[stream_slots[sid]]) for sid in stream_ids]
        status = bf16.ext.bf16_wgrad_many(
            list(inputs),
            list(grad_outputs),
            list(main_grads),
            placements,
            stream_ids,
            list(workspaces),
            self._sm_table,
            bf16.n_sms,
            bf16.n1,
            bf16.maxc,
            bf16.l2_bytes,
            bf16.wgrad_ownership,
            accumulate,
            scratches,
            bf16.deterministic,
        )
        if any(st < 0 for st in status):
            need_by_slot: dict[int, int] = {}
            for sid, st in zip(stream_ids, status):
                if st < 0:
                    slot = stream_slots[sid]
                    need_by_slot[slot] = max(need_by_slot.get(slot, 0), -int(st))
            for slot, need in need_by_slot.items():
                bf16.scratch(need, rep_streams[slot], slot=slot)
            scratches = [bf16.peek_scratch(stream_slots[sid], rep_streams[stream_slots[sid]]) for sid in stream_ids]
            status = bf16.ext.bf16_wgrad_many(
                list(inputs),
                list(grad_outputs),
                list(main_grads),
                placements,
                stream_ids,
                list(workspaces),
                self._sm_table,
                bf16.n_sms,
                bf16.n1,
                bf16.maxc,
                bf16.l2_bytes,
                bf16.wgrad_ownership,
                accumulate,
                scratches,
                bf16.deterministic,
            )
        for e, st in enumerate(status):
            if st == 2:  # the plan does not fit the launch parameters: host plan on the call's stream
                slot = stream_slots[stream_ids[e]]
                with torch.cuda.stream(streams[e]):
                    key, plan = bf16.plan_wgrad(inputs[e], grad_outputs[e], main_grads[e])
                    if not accumulate:
                        main_grads[e].zero_()
                    bf16.launch(KIND_WGRAD, grad_outputs[e], inputs[e], main_grads[e], key, plan, slot=slot)
        return main_grads

    def mxfp8_fprop(
        self,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        input: torch.Tensor,
        input_scale: torch.Tensor,
        out: torch.Tensor,
    ) -> torch.Tensor:
        """``out[T, N] = dequant(input)[T, K] @ dequant(weight)[N, K]^T`` for MXFP8 operands, BF16 output.

        ``input`` / ``weight``: E4M3 data, 2-D (``torch.uint8`` or ``torch.float8_e4m3fn``) with contiguous, 16-byte
        aligned rows of exactly ``K`` bytes; ``K`` a positive multiple of 128. ``input_scale`` / ``weight_scale``: E8M0
        scales of 32 consecutive elements of a row (``torch.uint8`` or ``torch.float8_e8m0fnu``), compact row-major
        ``[>= rows, >= K / 32]`` with contiguous rows (Transformer Engine's row-wise ``scale_inv`` without GEMM
        swizzle). ``out``: BF16 ``[T, N]`` with contiguous, 16-byte aligned rows; ``N`` a positive multiple of 8.
        Products are accumulated in fp32 over K in ascending order and rounded to BF16 once. ``T == 0`` launches
        nothing."""

        _check_current_device(self.device)
        _check_mx_data(input, "input", self.device)
        _check_mx_data(weight, "weight", self.device)
        _check_matrix(out, "out", _BF16, self.device)
        T, K = input.shape
        N = weight.shape[0]
        if weight.shape[1] != K or tuple(out.shape) != (T, N):
            raise ValueError(
                f"mxfp8_fprop shapes do not match: input {tuple(input.shape)}, weight {tuple(weight.shape)}, "
                f"out {tuple(out.shape)}"
            )
        if K < _MXFP8_K_MULTIPLE or K % _MXFP8_K_MULTIPLE or N < 8 or N % 8 or max(T, N, K) > _MAX_EXTENT:
            raise ValueError(
                f"unsupported extents: T {T}, N {N}, K {K} (K a positive multiple of 128, N a positive multiple of 8)"
            )
        _check_mx_scale(input_scale, "input_scale", T, K // 32, self.device)
        _check_mx_scale(weight_scale, "weight_scale", N, K // 32, self.device)
        _check_no_overlap(out, "out", (("input", input), ("weight", weight)))
        if T == 0:
            return out
        x, w = _bytes(input), _bytes(weight)
        key, plan = self._mxfp8.plan(x, w, out)
        self._mxfp8.launch(x, _bytes(input_scale), w, _bytes(weight_scale), out, key, plan)
        return out


class DieAwareGroupedGemm:
    """Die-aware grouped GEMMs of routed experts on one CUDA device: the NVFP4 forward product
    (``nvfp4_expert_fprop``) and the NVFP4 expert dgrad (``nvfp4_expert_dgrad``).

    The object owns the SM-to-die table, the plans (at most ``plan_cache_size``, least recently used first out) with
    their workspaces and the buffers of the converted scales. Calls are enqueued on the current stream without host
    synchronisation and must be ordered on the GPU (one stream, or streams ordered with events). A call can be captured
    into a CUDA Graph after the same call has run once outside the capture; the plans used by a graph stay alive with
    the object. ``sm_table`` as for ``DieAwareGemm``.
    """

    def __init__(
        self,
        device=None,
        *,
        plan_cache_size: int = 1024,
        sm_table: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ):
        if not isinstance(plan_cache_size, int) or plan_cache_size < 1:
            raise ValueError(f"plan_cache_size must be a positive int, got {plan_cache_size!r}")
        if not isinstance(deterministic, bool):
            raise TypeError(f"deterministic must be a bool, got {type(deterministic).__name__}")
        self.device = _resolve_device(device)
        extension = jit.load_extension(self.device)
        self._sm_table, sms_die1 = _domain_table(self.device, sm_table)
        properties = torch.cuda.get_device_properties(self.device)
        wide = torch.cuda.get_device_capability(self.device) == (10, 3)
        self._fprop = Nvfp4GroupedFpropPlanner(
            extension, self.device, self._sm_table, sms_die1, properties.L2_cache_size, wide, plan_cache_size
        )
        self._dgrad = Nvfp4ExpertDgradPlanner(extension, self.device, self._sm_table, sms_die1, plan_cache_size)
        self._dgrad.bf16.deterministic = deterministic
        self.deterministic = deterministic
        torch.cuda.current_stream(self.device).synchronize()  # the SM table is in place for every stream

    def nvfp4_expert_dgrad(
        self,
        weights: Sequence[Nvfp4Tensor],
        grad_output,
        grad_input: torch.Tensor,
        m_splits: Sequence[int],
        workspace: torch.Tensor,
    ) -> torch.Tensor:
        """``grad_input[rows of e] = grad_output_e @ dequant(weights[e])`` for every expert e with ``m_splits[e] > 0``.

        The experts own consecutive row ranges of ``grad_input`` [T, K_in] (BF16), ``m_splits[e]`` rows each, in expert
        order. ``grad_output`` is one BF16 tensor [T, N_out] with the same rows, or a sequence with one BF16 tensor
        ``[m_splits[e], N_out]`` per expert. ``weights[e]``: the row-wise NVFP4 storage of the weight [N_out, K_in]
        (data ``[N_out, K_in / 2]``, scale ``[>= N_out, >= K_in / 16]``, amax with 1 value or ``N_out`` values (one per
        row), E4M3 maximum 448 or 256). ``N_out`` a positive multiple of 8, ``K_in`` of 16; activation rows 16-byte
        aligned (weight storage rows need no alignment). ``workspace``: a contiguous BF16 CUDA tensor of at least
        ``min(16, experts with rows) * N_out * K_in`` elements that receives the dequantized weights (allocate it in
        die-striped memory for the die split). Each weight element is ``BF16_RN(E2M1 * ((E4M3 * amax) * (1 / (6 *
        e4m3_max))))`` (fp32 steps, Transformer Engine's dequantization); products are accumulated in fp32 and every
        output element is rounded to BF16 once. Up to 16 experts run as one launch; more are cut into launch groups
        (each overwrites only its own rows)."""

        _check_current_device(self.device)
        device = self.device
        _check_matrix(grad_input, "grad_input", _BF16, device)
        ne = len(weights)
        if ne < 1 or len(m_splits) != ne or not all(isinstance(m, int) and m >= 0 for m in m_splits):
            raise ValueError("nvfp4_expert_dgrad needs one non-negative int split per weight")
        T, k_in = grad_input.shape
        if sum(m_splits) != T:
            raise ValueError(f"m_splits must sum to the {T} rows of grad_input")
        single = isinstance(grad_output, torch.Tensor)
        if single:
            _check_matrix(grad_output, "grad_output", _BF16, device)
            if grad_output.shape[0] != T:
                raise ValueError("grad_output and grad_input differ in rows")
            n_out = grad_output.shape[1]
        else:
            grads = list(grad_output)
            if len(grads) != ne:
                raise ValueError("nvfp4_expert_dgrad needs one grad_output per weight")
            n_out = grads[0].shape[1] if isinstance(grads[0], torch.Tensor) else 0
            for e, (g, m) in enumerate(zip(grads, m_splits)):
                _check_matrix(g, f"grad_output[{e}]", _BF16, device)
                if g.shape[0] != m or g.shape[1] != n_out:
                    raise ValueError(f"grad_output[{e}] has shape {tuple(g.shape)}, expected {(m, n_out)}")
        if n_out < 8 or n_out % 8 or k_in < 16 or k_in % 16 or max(n_out, k_in, T) > _MAX_EXTENT \
                or n_out * (k_in // 8) > (1 << 31) - 2049:
            raise ValueError(f"unsupported extents: N_out {n_out}, K_in {k_in} (N_out a positive multiple of 8, K_in "
                             f"of 16)")
        packed_shape = (n_out, k_in // 2)
        for e, w in enumerate(weights):
            _check_nvfp4(w, f"weights[{e}]", device, per_row_amax=True, aligned_rows=False)
            scale = w.scale
            if w.data.shape != packed_shape:
                raise ValueError(f"weights[{e}].data must have shape {packed_shape}, got {tuple(w.data.shape)}")
            if scale.shape[0] < n_out or scale.shape[1] < k_in // 16:
                raise ValueError(f"weights[{e}].scale must be [>= {n_out}, >= {k_in // 16}] with contiguous rows")
            if w.amax.numel() not in (1, n_out):
                raise ValueError(f"weights[{e}].amax must hold 1 or {n_out} values, got {w.amax.numel()}")
            if w.e4m3_max not in (256, 448):
                raise ValueError(f"weights[{e}].e4m3_max must be 448 or 256")
        active = [e for e in range(ne) if m_splits[e]]
        if not active:
            return grad_input
        need = min(GROUP_MAX, len(active)) * n_out * k_in
        if not isinstance(workspace, torch.Tensor) or workspace.device != device or workspace.dtype != _BF16 \
                or not workspace.is_contiguous() or workspace.numel() < need or workspace.data_ptr() % 16:
            raise ValueError(f"workspace must be a contiguous, 16-byte aligned BF16 tensor on {device} with at least "
                             f"{need} elements")
        _check_dgrad_overlaps(grad_input, workspace, need, [grad_output] if single else grads, weights)
        offsets = list(itertools.accumulate(m_splits, initial=0))
        planner = self._dgrad
        # Every launch group is checked (and any M-split group planned) before the first launch, so a rejected call
        # leaves grad_input untouched. When die information, shape and workspace placement allow the die split, the
        # group is planned and launched in C++ without a device plan.
        prepared = []
        for g0 in range(0, len(active), GROUP_MAX):
            experts = active[g0 : g0 + GROUP_MAX]
            rows = [m_splits[e] for e in experts]
            m_tiles = sum(ceil_div(m, 256) for m in rows)
            if m_tiles > MAX_GROUP_M_TILES:
                raise ValueError(f"{m_tiles} M tiles of one launch group exceed the plan capacity {MAX_GROUP_M_TILES}")
            input_offsets = [offsets[e] for e in experts]
            if single:
                dys, output_offsets = [grad_output] * len(experts), input_offsets
            else:
                dys, output_offsets = [grads[e] for e in experts], [0] * len(experts)
            sl = planner.die_split_slots(n_out, k_in, len(experts), workspace)
            # A die-split launch uses m_tiles * (k_in / 512) units plus at most 2 * maxc tail pieces; near the item
            # limit, pre-build the M-split plan as well so capacity is validated before any earlier group launches.
            plan_pair = None
            if sl is None or m_tiles * ceil_div(k_in, 512) + 2 * planner.maxc > 65534:
                plan_pair = planner.plan(n_out, k_in, rows, dys, output_offsets, grad_input, input_offsets, workspace)
            prepared.append((experts, rows, dys, output_offsets, input_offsets, sl, plan_pair))
        for experts, rows, dys, output_offsets, input_offsets, sl, plan_pair in prepared:
            ws = [weights[e] for e in experts]
            packed = [_bytes(w.data) for w in ws]
            scales = [_bytes(w.scale) for w in ws]
            amaxes = [w.amax for w in ws]
            e4m3_max = [int(w.e4m3_max) for w in ws]
            if sl is not None and planner.launch_die_split(
                packed, scales, amaxes, e4m3_max, rows, dys, output_offsets, grad_input, input_offsets, workspace, sl
            ):
                continue
            if plan_pair is None:
                plan_pair = planner.plan(n_out, k_in, rows, dys, output_offsets, grad_input, input_offsets, workspace)
            key, plan = plan_pair
            planner.launch(
                packed, scales, amaxes, e4m3_max, rows, dys, output_offsets, grad_input, input_offsets, workspace, key,
                plan,
            )
        return grad_input

    def nvfp4_expert_fprop(
        self, weights: Sequence[Nvfp4Tensor], inputs: Sequence[Nvfp4Tensor], out: torch.Tensor
    ) -> torch.Tensor:
        """Rows of expert e in ``out`` = ``alpha_e * dequant(inputs[e]) @ dequant(weights[e])^T`` (Transformer Engine
        grouped GEMM, layout TN, single output), with ``alpha_e = fl(fl(amax_w * amax_x) * fl(1 / (6 * 6 * 448 *
        448)))`` and the experts' rows back to back in expert order.

        1 to 16 experts. ``weights[e]``: ``[N, K]`` NVFP4 (data ``[N, K / 2]``), ``inputs[e]``: ``[m_e, K]`` NVFP4
        (``m_e`` may be 0); per-tensor amax (one fp32 value) and E4M3 maximum 448 for both. Data and scale rows are
        16-byte aligned; ``K`` a positive multiple of 256, ``N`` a positive multiple of 8. ``out``: BF16 ``[sum m_e,
        N]`` with contiguous, 16-byte aligned rows; rows of experts with ``m_e = 0`` do not exist."""

        _check_current_device(self.device)
        n = len(weights)
        if not 1 <= n <= GROUP_MAX or len(inputs) != n:
            raise ValueError(f"nvfp4_expert_fprop takes 1 to {GROUP_MAX} experts and one input per weight, got "
                             f"{n} weights and {len(inputs)} inputs")
        for e, (w, x) in enumerate(zip(weights, inputs)):
            _check_nvfp4(w, f"weights[{e}]", self.device, per_row_amax=False, aligned_rows=True)
            _check_nvfp4(x, f"inputs[{e}]", self.device, per_row_amax=False, aligned_rows=True)
        N, kb2 = weights[0].data.shape
        K = 2 * kb2
        rows = [int(x.data.shape[0]) for x in inputs]
        _check_matrix(out, "out", _BF16, self.device)
        if K < NVFP4_K_TILE or K % NVFP4_K_TILE or N < 8 or N % 8 or max(N, K, sum(rows)) > _MAX_EXTENT:
            raise ValueError(f"unsupported extents: N {N}, K {K} (K a positive multiple of 256, N of 8)")
        if tuple(out.shape) != (sum(rows), N):
            raise ValueError(f"out must have shape {(sum(rows), N)}, got {tuple(out.shape)}")
        for e, (w, x) in enumerate(zip(weights, inputs)):
            if tuple(w.data.shape) != (N, kb2) or x.data.shape[1] != kb2:
                raise ValueError(f"expert {e}: weight data {tuple(w.data.shape)} / input data {tuple(x.data.shape)} "
                                 f"do not match [N, K / 2] = {(N, kb2)} / [m, K / 2]")
            _check_nvfp4_scale(w.scale, f"weights[{e}].scale", N, K // 16)
            if rows[e]:
                _check_nvfp4_scale(x.scale, f"inputs[{e}].scale", rows[e], K // 16)
            if int(w.e4m3_max) != 448 or int(x.e4m3_max) != 448:
                raise ValueError(f"expert {e}: nvfp4_expert_fprop supports the E4M3 maximum 448 only")
            _check_no_overlap(out, "out", ((f"weights[{e}].data", w.data), (f"inputs[{e}].data", x.data)))
        if sum(rows) == 0:
            return out
        planner = self._fprop
        ws = [(_bytes(w.data), _bytes(w.scale), w.amax) for w in weights]
        xs = [(_bytes(x.data), _bytes(x.scale), x.amax) for x in inputs]
        key, plan, bases = planner.plan(N, kb2, rows, planner.anchors(xs, out, rows), [w[0] for w in ws])
        planner.launch(ws, xs, out, rows, key, plan, bases)
        return out


def _bytes(t: torch.Tensor) -> torch.Tensor:
    return t if t.dtype == torch.uint8 else t.view(torch.uint8)


def _check_nvfp4(t, name: str, device: torch.device, *, per_row_amax: bool, aligned_rows: bool) -> None:
    if not isinstance(t, Nvfp4Tensor):
        raise TypeError(f"{name} must be an Nvfp4Tensor, got {type(t).__name__}")
    data, scale, amax = t.data, t.scale, t.amax
    if not (isinstance(data, torch.Tensor) and isinstance(scale, torch.Tensor) and isinstance(amax, torch.Tensor)):
        raise TypeError(f"{name}: data, scale and amax must be torch.Tensor objects")
    if data.device != device or scale.device != device or amax.device != device:
        raise ValueError(f"{name}: data, scale and amax must be on {device}")
    if data.dtype not in _FP4_DTYPES:
        raise TypeError(f"{name}.data must hold packed E2M1 codes as torch.uint8, got {data.dtype}")
    if scale.dtype not in _E4M3_SCALE_DTYPES:
        raise TypeError(f"{name}.scale must hold E4M3 scales as torch.uint8 or torch.float8_e4m3fn, got {scale.dtype}")
    if data.dim() != 2 or data.stride(1) != 1 or data.stride(0) < data.shape[1]:
        raise ValueError(f"{name}.data must be 2-D with contiguous rows, got shape {tuple(data.shape)} "
                         f"stride {data.stride()}")
    if scale.dim() != 2 or scale.stride(1) != 1:
        raise ValueError(f"{name}.scale must be 2-D with contiguous rows, got shape {tuple(scale.shape)}")
    if aligned_rows and data.shape[0] and (data.data_ptr() % 16 or data.stride(0) % 16):
        raise ValueError(f"{name}.data rows must be 16-byte aligned")
    if amax.dtype != _FP32 or not amax.is_contiguous():
        raise TypeError(f"{name}.amax must be a contiguous fp32 tensor")
    if not per_row_amax and amax.numel() != 1:
        raise ValueError(f"{name}.amax must hold one value, got {amax.numel()}")


def _check_nvfp4_scale(scale: torch.Tensor, name: str, rows: int, cols: int) -> None:
    if scale.dim() != 2 or scale.stride(1) != 1 or scale.shape[0] < rows or scale.shape[1] < cols:
        raise ValueError(f"{name} must be [>= {rows}, >= {cols}] with contiguous rows, got shape {tuple(scale.shape)} "
                         f"stride {scale.stride()}")
    if scale.data_ptr() % 16 or scale.stride(0) % 16:
        raise ValueError(f"{name} rows must be 16-byte aligned (row stride {scale.stride(0)} bytes)")


def _check_mx_data(t, name: str, device: torch.device) -> None:
    if not isinstance(t, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(t).__name__}")
    if t.device != device:
        raise ValueError(f"{name} must be on {device}, got {t.device}")
    if t.dtype not in _E4M3_DTYPES:
        raise TypeError(f"{name} must hold E4M3 data as torch.uint8 or torch.float8_e4m3fn, got {t.dtype}")
    if t.dim() != 2 or t.stride(1) != 1 or t.data_ptr() % 16 or t.stride(0) % 16 or t.stride(0) < t.shape[1]:
        raise ValueError(f"{name} must be 2-D with contiguous, 16-byte aligned rows, got shape {tuple(t.shape)} "
                         f"stride {t.stride()}")


def _check_mx_scale(t, name: str, rows: int, cols: int, device: torch.device) -> None:
    if not isinstance(t, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(t).__name__}")
    if t.device != device:
        raise ValueError(f"{name} must be on {device}, got {t.device}")
    if t.dtype not in _E8M0_DTYPES:
        raise TypeError(f"{name} must hold E8M0 scales as torch.uint8 or torch.float8_e8m0fnu, got {t.dtype}")
    if t.dim() != 2 or t.stride(1) != 1 or t.shape[0] < rows or t.shape[1] < cols or t.stride(0) < t.shape[1]:
        raise ValueError(f"{name} must be [>= {rows}, >= {cols}] with contiguous rows, got shape {tuple(t.shape)} "
                         f"stride {t.stride()}")


def _check_extents(T: int, n_out: int, k_in: int) -> None:
    if n_out < 1 or k_in < 8 or k_in % 8 or max(T, n_out, k_in) > _MAX_EXTENT:
        raise ValueError(
            f"unsupported extents: T {T}, N_out {n_out}, K_in {k_in} (N_out >= 1, K_in a positive multiple of 8, all "
            f"below 2^31 - 1024)"
        )


__all__ = ["DieAwareGemm", "DieAwareGroupedGemm", "Nvfp4Tensor"]
