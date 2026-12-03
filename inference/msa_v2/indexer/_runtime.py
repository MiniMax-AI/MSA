"""Shared runtime helpers and runner lifecycle of the MSA v2 TP1 indexers."""

from __future__ import annotations

import enum
import math
from contextlib import contextmanager
from dataclasses import dataclass

from cutlass.cute.runtime import from_dlpack
import torch

try:
    import tvm_ffi
except ImportError:  # pragma: no cover
    tvm_ffi = None

INDEX_HEADS = 16
INDEX_DIM = 128
BLOCK_SIZE = 16
TOPK_CAPACITY = 128
TOPK_BITMAP_TIERS = (4096, 8192, 16384, 32768, 65536)
TOPK_MAX_KV_TOKENS = TOPK_BITMAP_TIERS[-1] * BLOCK_SIZE
# The bs=1 Q8KV4 runner's score kernels are built for at most 32768 blocks per row.
RUNNER_MAX_KV_TOKENS = 32768 * BLOCK_SIZE
# The TopK selector addresses one launch's score surface with 32-bit offsets.
MAX_SCORE_ELEMENTS = 1 << 31
# Compact NVFP4 index-cache page read by the Q8KV4 and Q4KV4 indexers.
PAGE_SIZE = 128
CENTROIDS_PER_BLOCK = 4
COMPACT_PAGE_SIZE = PAGE_SIZE // BLOCK_SIZE * CENTROIDS_PER_BLOCK
PACKED_DIM = INDEX_DIM // 2
SCALE_GROUP_SIZE = 16
SCALE_DIM = INDEX_DIM // SCALE_GROUP_SIZE


@dataclass(frozen=True)
class IndexerShapePlan:
    """Validated active shape and the compile-time TopK tier it requires."""

    q_len: int
    kv_len: int
    kv_block_stride: int
    max_kv_blocks: int


# Score GEMM launches: the Q8KV4 planner names its schedules with
# ScoreVariant; the Q4KV4 planner sets ``variant`` to its own family.
class ScoreVariant(enum.IntEnum):
    """Score GEMM schedule a launch runs (a runtime scalar of the compiled forward)."""

    NONE = 0
    NARROW = 1
    WIDE = 2
    Q12 = 3
    TRIPLE = 4
    REUSE = 5
    LATENCY = 6
    TINY = 7
    MID = 8
    TINY_FUSED = 9
    NARROW_FUSED = 10
    LATENCY_FUSED = 11
    LATENCY_ONE_FUSED = 12
    LATENCY_ONE_FUSED_SPLIT = 13
    CLUSTER_SHORT = 14
    CLUSTER = 15
    CLUSTER_ONE = 16
    CLUSTER_ONE_KEYS2 = 17
    CLUSTER_ONE_KEYS3 = 18
    PAIR = 19
    PERSIST16 = 20
    # The one-panel decode variants below are built and compiled only for
    # SM103 paged plans (``one_panel_decode``).
    # TINY_FUSED with the sequential group order (requests of more than
    # PIPELINE_MAX_QUERIES queries).
    TINY_FUSED_SEQ = 21
    # 22 and 25 are unused.
    # TINY_FUSED with one four-query panel and inline page lookups (4096-tier
    # decode launches whose requests hold two to PIPELINE_MAX_QUERIES
    # queries).
    TINY_FUSED_Q4 = 23
    # TINY_FUSED_Q4 with one one-query panel (N=16), for 4096-tier decode
    # launches whose requests all hold a single query.
    TINY_FUSED_Q1 = 24
    # The ring-staged one-query panel with three CTAs per SM (two K stages,
    # 128 TMEM columns, 96-register math group), above the 4096-block tier.
    TINY_FUSED_LA1_T3 = 26
    # The ring-staged four-query panel with three CTAs per SM (two K stages,
    # two accumulator stages, three ring slots), above the 4096-block tier.
    TINY_FUSED_LA_T3 = 27
    # LATENCY_ONE_FUSED, LATENCY_ONE_FUSED_SPLIT and TINY_FUSED_SEQ with the
    # per-thread staging (``thread_staging``), for decode launches of one
    # request of five to eight queries.
    LATENCY_ONE_FUSED_THREADS = 28
    LATENCY_ONE_FUSED_SPLIT_THREADS = 29
    TINY_FUSED_SEQ_THREADS = 30
    # TINY_FUSED_Q1 and TINY_FUSED_LA1_T3 with segmented CTAs (even shares
    # of the concatenated tiles, ``ScheduleMode.SEGMENTED``), for launches
    # whose capacity share exceeds SEGMENT_MIN_SHARE_TILES tiles per CTA.
    TINY_FUSED_Q1_SEG = 31
    TINY_FUSED_LA1_T3_SEG = 32
    # The ring-staged eight-query panel with two CTAs per SM (two K stages,
    # two accumulator stages, lagged drains), for decode launches above the
    # 4096-block tier of at least RING_DECODE_MIN_TASKS requests holding five
    # to eight queries.
    TINY_FUSED_LA8 = 33
    # TINY_FUSED_Q4, TINY_FUSED_Q1 and TINY_FUSED_Q1_SEG whose CTAs choose
    # the ring or the register staging from their own work entry
    # (``ring_choice``), for 4096-tier launches whose capacity share reaches
    # RING_MIN_CTA_TILES tiles per CTA.
    TINY_FUSED_Q4_RC = 34
    TINY_FUSED_Q1_RC = 35
    TINY_FUSED_Q1_SEG_RC = 36


@dataclass(frozen=True)
class ScoreLaunch:
    """One score GEMM launch of a plan: schedule, task width and work decomposition.

    ``task_queries`` is the query width of one task (a request's queries are
    cut into tasks of that many), ``tile_centers`` the centers of one K tile.
    ``mode`` is the ``ScheduleMode`` of the plan's schedule kernel:
    ``UNIFORM`` grids are (task slots, K splits) = (grid_x, grid_y);
    ``BALANCED`` grids are (grid_x, 1) CTAs dealing ``target`` CTAs' worth of
    K tiles; ``PERSISTENT`` grids are fixed per variant (grid_x CTAs).
    ``k_dequant`` launches read the E4M3 workspace of the K dequant stage.
    """

    variant: ScoreVariant
    task_queries: int
    tile_centers: int
    mode: int
    grid_x: int
    grid_y: int
    target: int
    k_dequant: bool

    @property
    def cluster_select(self) -> bool:
        return self.variant in _CLUSTER_VARIANTS


_CLUSTER_VARIANTS = frozenset(
    (
        ScoreVariant.CLUSTER_SHORT,
        ScoreVariant.CLUSTER,
        ScoreVariant.CLUSTER_ONE,
        ScoreVariant.CLUSTER_ONE_KEYS2,
        ScoreVariant.CLUSTER_ONE_KEYS3,
    )
)


def canonical_cuda_device(device: torch.device) -> torch.device:
    """Resolve an indexed CUDA device for ownership and cache keys."""

    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError(f"device must be CUDA, got {device}")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return device


def is_capturing(device: torch.device) -> bool:
    """Return whether the device's current stream is under graph capture."""

    with torch.cuda.device(device):
        return torch.cuda.is_current_stream_capturing()


@contextmanager
def stream_context(device: torch.device):
    """Bind TVM FFI to the target device's current PyTorch stream."""

    with torch.cuda.device(device):
        if tvm_ffi is None:
            yield
        else:
            with tvm_ffi.use_torch_stream():
                yield


def as_dynamic_tensor(tensor: torch.Tensor, *, assumed_align: int = 16):
    """Describe an aligned tensor to CuTe with a dynamic layout.

    ``assumed_align`` (bytes, default 16) is the alignment the kernels may
    rely on. Pass a smaller value for a view whose start is not 16-byte
    aligned and that the kernels reach with scalar accesses only.
    """

    return from_dlpack(
        tensor, assumed_align=assumed_align, enable_tvm_ffi=True
    ).mark_layout_dynamic(leading_dim=tensor.ndim - 1)


def check_cuda_tensor(
    tensor: torch.Tensor,
    *,
    name: str,
    device: torch.device,
    alignment: int = 16,
) -> None:
    """Validate storage properties assumed by the CuTe tensor descriptor."""

    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if tensor.device != device:
        raise ValueError(f"{name} must live on {device}")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    if tensor.data_ptr() % alignment:
        raise ValueError(f"{name} must be {alignment}-byte aligned")


def positive_int(name: str, value: int) -> int:
    """Validate integer shape arguments without accepting booleans."""

    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def kv_block_stride(kv_len: int) -> int:
    """Return the compact, 32-block-aligned dense-score row stride."""

    kv_len = positive_int("kv_len", kv_len)
    num_kv_blocks = (kv_len + BLOCK_SIZE - 1) // BLOCK_SIZE
    return (num_kv_blocks + 31) // 32 * 32


def max_kv_blocks_for(kv_len: int) -> int:
    """Select the smallest compile-time TopK bitmap tier for ``kv_len``."""

    kv_len = positive_int("kv_len", kv_len)
    num_kv_blocks = (kv_len + BLOCK_SIZE - 1) // BLOCK_SIZE
    for tier in TOPK_BITMAP_TIERS:
        if num_kv_blocks <= tier:
            return tier
    raise ValueError(f"the indexer TopK supports at most {TOPK_MAX_KV_TOKENS} KV tokens")


def make_shape_plan(
    q_len: int,
    kv_len: int,
    *,
    q_capacity: int,
    kv_capacity: int,
) -> IndexerShapePlan:
    """Validate an active shape against one runner's fixed capacities."""

    q_len = positive_int("q_len", q_len)
    kv_len = positive_int("kv_len", kv_len)
    q_capacity = positive_int("q_capacity", q_capacity)
    kv_capacity = positive_int("kv_capacity", kv_capacity)
    if kv_capacity > RUNNER_MAX_KV_TOKENS:
        raise ValueError(
            f"the bs=1 Q8KV4 indexer runner supports at most {RUNNER_MAX_KV_TOKENS} "
            "KV tokens"
        )
    if q_len > q_capacity:
        raise ValueError(f"q_len {q_len} exceeds runner capacity {q_capacity}")
    if kv_len > kv_capacity:
        raise ValueError(f"kv_len {kv_len} exceeds runner capacity {kv_capacity}")
    if q_len > kv_len:
        # Bottom-right causal: every query row sees at least its own token.
        raise ValueError(f"q_len {q_len} exceeds kv_len {kv_len}")
    return IndexerShapePlan(
        q_len=q_len,
        kv_len=kv_len,
        kv_block_stride=kv_block_stride(kv_len),
        max_kv_blocks=max_kv_blocks_for(kv_len),
    )


class DenseScoreIndexerRunner:
    """``plan``/``run`` lifecycle of the Q8KV4 runner.

    The base owns the capacity-sized dense score and TopK storage plus the
    bs=1 ``cu_q``/``cu_kv`` pair. A subclass adds its own storage and device
    facts after ``super().__init__``, then calls ``plan``; it provides
    ``_make_workspace`` and ``_bind`` and forwards ``run`` to ``_run``.
    """

    def __init__(
        self,
        q_len: int,
        kv_len: int,
        device: torch.device,
        *,
        q_capacity: int | None,
        kv_capacity: int | None,
        use_fp16_score: bool,
    ) -> None:
        if type(use_fp16_score) is not bool:
            raise TypeError("use_fp16_score must be a bool")
        self._score_dtype = torch.float16 if use_fp16_score else torch.float32
        q_len = positive_int("q_len", q_len)
        kv_len = positive_int("kv_len", kv_len)
        self._q_capacity = positive_int(
            "q_capacity", q_len if q_capacity is None else q_capacity
        )
        self._kv_capacity = positive_int(
            "kv_capacity", kv_len if kv_capacity is None else kv_capacity
        )
        make_shape_plan(
            q_len,
            kv_len,
            q_capacity=self.q_capacity,
            kv_capacity=self.kv_capacity,
        )
        self.device = canonical_cuda_device(device)
        if is_capturing(self.device):
            raise RuntimeError(
                "runner construction is not allowed during CUDA Graph capture"
            )

        score_elements = self.q_capacity * kv_block_stride(self.kv_capacity)
        self._topk_score_storage = torch.empty(
            score_elements, dtype=self._score_dtype, device=self.device
        )
        self._topk_idx_storage = torch.empty(
            (self.q_capacity, TOPK_CAPACITY),
            dtype=torch.int32,
            device=self.device,
        )
        self._topk_length_storage = torch.empty(
            (self.q_capacity,), dtype=torch.int32, device=self.device
        )
        self.cu_q = torch.zeros((2,), dtype=torch.int32, device=self.device)
        self.cu_kv = torch.zeros((2,), dtype=torch.int32, device=self.device)

        self._capability = torch.cuda.get_device_capability(self.device)
        self._shape: IndexerShapePlan | None = None
        self._workspace = None
        self._closed = False
        self._compiled = None
        self._cute_tensors = None
        self._runtime_args = None
        self._bound_inputs = None

    @property
    def q_capacity(self) -> int:
        return self._q_capacity

    @property
    def kv_capacity(self) -> int:
        return self._kv_capacity

    @property
    def q_len(self) -> int:
        return self._require_plan().q_len

    @property
    def kv_len(self) -> int:
        return self._require_plan().kv_len

    @property
    def kv_block_stride(self) -> int:
        return self._require_plan().kv_block_stride

    @property
    def max_kv_blocks(self) -> int:
        return self._require_plan().max_kv_blocks

    @property
    def workspace(self):
        """Active runner-owned workspace, or ``None`` when unplanned/closed."""

        return self._workspace

    def _require_plan(self) -> IndexerShapePlan:
        if self._closed:
            raise RuntimeError("runner is closed")
        if self._shape is None or self._workspace is None:
            raise RuntimeError("plan() must be called before run()")
        return self._shape

    def _drop_binding(self) -> None:
        self._compiled = None
        self._cute_tensors = None
        self._runtime_args = None
        # DLPack descriptors do not own the torch tensors they address.
        self._bound_inputs = None

    def _unplan(self) -> None:
        self._shape = None
        self._workspace = None
        self._drop_binding()

    def _output_views(self, shape: IndexerShapePlan) -> dict[str, torch.Tensor]:
        """Active-shape views of the score and TopK storage."""

        score_size = shape.q_len * shape.kv_block_stride
        return dict(
            topk_score=self._topk_score_storage[:score_size].view(
                shape.q_len, shape.kv_block_stride
            ),
            topk_idx=self._topk_idx_storage[: shape.q_len],
            topk_length=self._topk_length_storage[: shape.q_len],
        )

    def plan(self, q_len: int, kv_len: int) -> None:
        """Select an active shape without changing any backing allocation.

        Re-planning the active shape is a no-op that keeps the live binding,
        so it is legal even during CUDA Graph capture. Changing shape must
        happen outside capture and after prior work has finished; it
        invalidates graphs captured from the previous plan, and the first
        ``run`` afterwards must be stream-ordered after it. A rejected shape
        deliberately leaves the runner unplanned rather than executable with
        stale state.
        """

        if self._closed:
            raise RuntimeError("runner is closed")
        try:
            shape = make_shape_plan(
                q_len,
                kv_len,
                q_capacity=self.q_capacity,
                kv_capacity=self.kv_capacity,
            )
        except (TypeError, ValueError):
            self._unplan()
            raise
        if self._shape == shape and self._workspace is not None:
            return
        if is_capturing(self.device):
            raise RuntimeError("plan() must be called outside CUDA Graph capture")
        self._unplan()
        self._workspace = self._make_workspace(shape)
        with torch.cuda.device(self.device):
            self.cu_q[1].fill_(shape.q_len)
            self.cu_kv[1].fill_(shape.kv_len)
        self._shape = shape

    def _run(
        self, inputs: tuple[torch.Tensor, ...], sm_scale: float | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Bind changed ``inputs``/``sm_scale`` outside capture, then launch."""

        if sm_scale is None:
            sm_scale = INDEX_DIM**-0.5
        sm_scale = float(sm_scale)
        if not (math.isfinite(sm_scale) and sm_scale > 0.0):
            raise ValueError("sm_scale must be a finite positive float")
        self._require_plan()
        num_inputs = len(inputs)
        needs_bind = self._bound_inputs is None or any(
            current is not previous
            for current, previous in zip(inputs, self._bound_inputs[:num_inputs])
        )
        needs_bind = needs_bind or (
            self._bound_inputs is not None
            and sm_scale != self._bound_inputs[num_inputs]
        )
        if needs_bind and is_capturing(self.device):
            raise RuntimeError(
                "run() must be warmed up with the same tensors before "
                "CUDA Graph capture"
            )
        if needs_bind:
            with torch.cuda.device(self.device):
                self._bind(*inputs, sm_scale)
        with stream_context(self.device):
            self._compiled(*self._cute_tensors, *self._runtime_args)
        ws = self._workspace
        assert ws is not None
        return (
            ws.topk_idx.unsqueeze(0),
            ws.topk_length.unsqueeze(0),
        )

    def close(self) -> None:
        """Release owned tensors after all launches and captured graphs finish."""

        if self._closed:
            return
        if is_capturing(self.device):
            raise RuntimeError("close() is not allowed during CUDA Graph capture")
        self._unplan()
        self._topk_score_storage = None
        self._topk_idx_storage = None
        self._topk_length_storage = None
        self.cu_q = None
        self.cu_kv = None
        self._closed = True
