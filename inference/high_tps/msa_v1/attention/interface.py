"""Unified MiniMax-M3.1 decode Attention interface (one request per call; up to 32 on the non-mega
default, the mega and the composed backends)."""

import math
from dataclasses import dataclass

import torch

from inference.high_tps.msa_v1.attention.communication import AttentionTpContext
from inference.high_tps.msa_v1.attention.plan import (
    AttentionBuffers,
    AttentionCache,
    AttentionPlan,
    BatchPlanInfo,
)
from inference.high_tps.msa_v1.attention.weights import AttentionWeights

# backend=None selects the non-mega Attention kernels (one stage-kernel chain per call); "mega"
# the single-kernel backend; "mega_v0", "composed" and "composed-subgraph" are deprecated.
BACKENDS = (None, "mega", "mega_v0", "composed", "composed-subgraph")
# Backends that serve several requests (BatchPlanInfo with B > 1) per call.
MULTI_REQUEST_BACKENDS = (None, "mega", "composed")
# Backends whose kernels bound their cross-CTA / cross-rank waits (wait_timeout_s).
WAIT_TIMEOUT_BACKENDS = (None, "mega", "mega_v0")
# Build variants of the mega backend: the default modules, or "long" (every kernel instance with
# the context-parallel indexer mode; a context with peer mappings).
MEGA_VARIANTS = (None, "long")


@dataclass(frozen=True)
class AttentionConfig:
    topk: int = 16
    sm_scale: float = 1.0 / math.sqrt(128.0)
    input_norm_eps: float = 1.0e-6
    head_norm_eps: float = 1.0e-6
    post_attention_norm_eps: float = 1.0e-6
    k_dequant_scale: float = 1.0
    v_dequant_scale: float = 1.0
    ki_dequant_scale: float = 1.0
    enable_pdl: bool = False
    # non-mega, mega and mega_v0 backends: seconds after which a wait on another CTA or TP rank
    # traps; 0 = never.
    # Nonzero selects a separate diagnostic binary; the duration remains runtime.
    wait_timeout_s: float = 0.0
    # mega_v0 only: adapt logical roles to the actual hardware cluster placement.
    enable_placement: bool = False


class AttentionRunner:
    """Own immutable weights and a selected implementation for bound plans."""

    def __init__(self, *, weights, config, tp_context, backend, variant=None):
        if backend not in BACKENDS:
            raise ValueError(f"unknown Attention backend: {backend}")
        if variant not in MEGA_VARIANTS:
            raise ValueError(f"unknown mega Attention variant: {variant!r} (one of {MEGA_VARIANTS})")
        if variant is not None and backend != "mega":
            raise ValueError("variant selects a build of the mega backend")
        if not isinstance(weights, AttentionWeights):
            raise TypeError("weights must be AttentionWeights")
        if not isinstance(config, AttentionConfig):
            raise TypeError("config must be AttentionConfig")
        if not isinstance(tp_context, AttentionTpContext):
            raise TypeError("tp_context must be AttentionTpContext")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("runner construction is not allowed during capture")
        if config.topk != 16 or any(
            not math.isfinite(value) or value <= 0
            for value in (
                config.sm_scale,
                config.input_norm_eps,
                config.head_norm_eps,
                config.post_attention_norm_eps,
                config.k_dequant_scale,
                config.v_dequant_scale,
                config.ki_dequant_scale,
            )
        ):
            raise ValueError(
                "Attention configuration requires topK=16 and finite positive scales/eps"
            )
        if not math.isfinite(config.wait_timeout_s) or not 0 <= config.wait_timeout_s < (2**63 / 1e9):
            raise ValueError("wait_timeout_s must be finite, non-negative and fit int64 nanoseconds")
        if backend not in WAIT_TIMEOUT_BACKENDS and config.wait_timeout_s != 0:
            raise ValueError(
                "wait_timeout_s is supported only by the non-mega, mega and mega_v0 backends"
            )
        if type(config.enable_placement) is not bool:
            raise TypeError("enable_placement must be a bool")
        if backend != "mega_v0" and config.enable_placement:
            raise ValueError("enable_placement is supported only by the mega_v0 backend")
        self.device = weights.validate()
        tp_context.validate(self.device)
        if self.device.index != torch.cuda.current_device():
            raise ValueError("select the weights' CUDA device before construction")
        if torch.cuda.get_device_capability(self.device) not in ((10, 0), (10, 3)):
            raise ValueError("Attention backends require SM100 or SM103")
        if backend is None:
            tp_context.require_multicast_workspace(self.device)
            from inference.high_tps.msa_v1.attention import _build
            from inference.high_tps.msa_v1.attention._kernel_backend import KernelAttentionBackend

            implementation = KernelAttentionBackend(_build.FAMILY)
        elif backend == "mega":
            tp_context.require_multicast_workspace(self.device)
            if variant is not None and not all(tp_context.workspace.peer_ptrs):
                raise ValueError(
                    "the long mega variant requires a context with peer mappings (its kernel "
                    "instances score long requests context-parallel)"
                )
            from inference.high_tps.msa_v1.mega_attention import MegaAttentionBackend

            implementation = MegaAttentionBackend(variant)
        elif backend == "mega_v0":
            tp_context.require_multicast_workspace(self.device)
            from inference.high_tps.msa_v1.deprecated.attention_mega_v0 import MegaBackend

            implementation = MegaBackend()
        else:
            tp_context.require_composed_workspace()
            if backend == "composed":
                from inference.high_tps.msa_v1.deprecated.attention_composed import ComposedBackend

                implementation = ComposedBackend()
            else:
                from inference.high_tps.msa_v1.deprecated.attention_composed_subgraph import (
                    ComposedSubgraphBackend,
                )

                implementation = ComposedSubgraphBackend()

        self.weights = weights
        self.config = config
        self.tp_context = tp_context
        self.backend = backend
        self.variant = variant
        self._backend = implementation

    def prepare(
        self,
        *,
        q_len: int,
        layer_input: torch.Tensor,
        positions: torch.Tensor,
        slot_mapping: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        cache: AttentionCache,
        buffers: AttentionBuffers,
        plan_info,
    ) -> AttentionPlan:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("plan preparation is not allowed during capture")
        if type(q_len) is not int or not 1 <= q_len <= 8:
            raise ValueError("q_len must be an integer in [1, 8]")
        batch = plan_info.batch_size if isinstance(plan_info, BatchPlanInfo) else 1
        if batch > 1 and self.backend not in MULTI_REQUEST_BACKENDS:
            raise ValueError(f"the {self.backend} backend serves one request per call")
        if isinstance(plan_info, BatchPlanInfo) and self.backend == "mega_v0":
            raise TypeError("mega_v0 Attention requires the plan of create_attention_plan")
        rows = 8 * batch
        if rows > self.tp_context.max_tokens:
            raise ValueError(
                f"the TP context serves {self.tp_context.max_tokens // 8} requests per call; "
                f"create it with max_tokens >= {rows}"
            )
        if not isinstance(cache, AttentionCache) or not isinstance(
            buffers, AttentionBuffers
        ):
            raise TypeError(
                "cache and buffers must use the public Attention dataclasses"
            )
        if layer_input.shape != (rows, 6144) or layer_input.dtype != torch.bfloat16:
            raise ValueError(f"layer_input must be physical BF16 [{rows}, 6144]")
        if positions.shape != (rows,) or slot_mapping.shape != (rows,):
            raise ValueError(f"positions and slot_mapping must be physical [{rows}]")
        if q_len < 8 and torch.any(slot_mapping.view(batch, 8)[:, : 8 - q_len] != -1).item():
            raise ValueError("leading padded rows of every request must use slot_mapping=-1")
        tensors = (
            layer_input,
            positions,
            slot_mapping,
            cos_sin_cache,
            *(getattr(cache, name) for name in cache.__dataclass_fields__),
            *(
                getattr(buffers, name)
                for name in buffers.__dataclass_fields__
                if name != "composed"
            ),
        )
        if buffers.composed is not None:
            tensors += tuple(
                getattr(buffers.composed, name)
                for name in buffers.composed.__dataclass_fields__
            )
        for tensor in tensors:
            if not isinstance(tensor, torch.Tensor) or tensor.device != self.device:
                raise ValueError(
                    "every bound tensor must reside on the weights' CUDA device"
                )
        if buffers.attention_residual.shape != (
            rows,
            6144,
        ) or buffers.post_attention_norm.shape != (rows, 6144):
            raise ValueError(f"Attention outputs must be physical [{rows}, 6144] buffers")
        if batch > 1:
            for name in ("kv_indices", "indexer_page_table"):
                table = getattr(cache, name)
                if table.dim() != 2 or table.size(0) != batch:
                    raise ValueError(
                        f"{name} must hold one page-table row per request: [{batch}, S]"
                    )
        plan = AttentionPlan(
            self,
            q_len=q_len,
            batch_size=batch,
            layer_input=layer_input,
            positions=positions,
            slot_mapping=slot_mapping,
            cos_sin_cache=cos_sin_cache,
            cache=cache,
            buffers=buffers,
            plan_info=plan_info,
        )
        self._backend.prepare(plan)
        return plan


def create_attention_runner(*, weights, config=None, tp_context, backend=None, variant=None):
    """Create a runner outside capture.

    ``backend=None`` (default): the non-mega Attention kernels; ``"mega"``: the single-kernel
    backend; ``"mega_v0"``, ``"composed"``, ``"composed-subgraph"``: deprecated baselines.
    ``variant="long"`` (``"mega"`` only, on a context with peer mappings): the long variant's
    modules, whose every kernel instance compiles the context-parallel indexer mode
    (``mega_attention._build.LONG_FAMILY``); a host keeping one graph per variant routes a call to
    it by ``mega_attention.selects_long``. The default modules are the same without ``variant``.
    """
    return AttentionRunner(
        weights=weights,
        config=AttentionConfig() if config is None else config,
        tp_context=tp_context,
        backend=backend,
        variant=variant,
    )
