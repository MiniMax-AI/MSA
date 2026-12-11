"""MiniMax-M3.1 DSpark draft backbone of several requests on TP4: the vocab-parallel embedding, the five dense
decoder layers and the final norm of B seven-row draft blocks in one launch per rank (the one-request backbone is
``inference.high_tps.msa_v1.mega_draft``)."""

from inference.high_tps.msa_v1.mega_draft_batch.interface import (
    KERNELS,
    DraftBatchInputs,
    DraftBatchPlan,
    DraftBatchTpContext,
    create_draft_batch_tp_context,
    select_kernel,
)

__all__ = [
    "KERNELS",
    "DraftBatchInputs",
    "DraftBatchPlan",
    "DraftBatchTpContext",
    "create_draft_batch_tp_context",
    "select_kernel",
]
