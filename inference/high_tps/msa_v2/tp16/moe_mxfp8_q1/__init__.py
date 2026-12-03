"""Single-token TP16 MoE decode layer of the MXFP8 checkpoint (the MTP / NextN draft step, 16 SM103 GPUs)."""

from __future__ import annotations

from inference.high_tps.msa_v2.tp16.moe_mxfp8_q1.interface import (
    MoeMxfp8DraftDecodeOutputs,
    MoeMxfp8DraftDecodeTp16Wrapper,
)

__all__ = ["MoeMxfp8DraftDecodeOutputs", "MoeMxfp8DraftDecodeTp16Wrapper"]
