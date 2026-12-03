"""TP4 module pipeline: one TP4 Attention call feeding the deprecated TP4 MoE (one request per call).

The decode layer's structure="module-pipeline" composed these before it moved to Attention DP2 x TP4
feeding the mega MoE TP8; ModulePipeline(attention, moe).prepare(**attention_inputs) binds the last
q_len rows of the Attention outputs to the TP4 MoE.
"""

from inference.high_tps.msa_v1.deprecated.layer_tp4_pipeline.module_pipeline import ModulePipeline
from inference.high_tps.msa_v1.deprecated.layer_tp4_pipeline.plan import DecodeLayerPlan

__all__ = ["DecodeLayerPlan", "ModulePipeline"]
