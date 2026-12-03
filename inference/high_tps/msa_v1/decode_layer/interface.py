"""Select the decode-layer structure: module-pipeline (Attention DP2 x TP4 + MoE TP8) or the
deprecated whole-kernel TP4 layer."""

from dataclasses import dataclass

from inference.high_tps.msa_v1.attention.weights import AttentionWeights


@dataclass(frozen=True)
class DecodeLayerWeights:
    """Weights of the deprecated whole-kernel structure: TP4 AttentionWeights and the deprecated
    TP4 MoE weights (inference.high_tps.msa_v1.deprecated.moe_tp4.MoeWeights)."""

    attention: AttentionWeights
    moe: object


def create_decode_layer_runner(
    *,
    structure,
    attention=None,
    moe=None,
    weights=None,
    tp_context=None,
    attention_config=None,
    moe_config=None,
):
    """Build a graph-safe layer runner outside capture.

    module-pipeline: the prepared runners of one layer, ``attention`` an AttentionRunner on this
    rank's TP4 group (non-mega or mega, see create_decode_layer_context) and ``moe`` a
    MoeDp2Tp8Runner of the mega or the non-mega MoE (the kind of the context's ``moe_backend``);
    ``runner.prepare(requests=(n_0, n_1), q_len=8, **attention_inputs)``. A MoE runner may serve
    several pipelines of its layer (its plans are independent): a layer whose host keeps a graph
    per mega Attention variant holds a second pipeline with the ``variant="long"`` runner.
    whole-kernel (deprecated, TP4 only): ``weights`` = DecodeLayerWeights and a mega-enabled TP4
    MoE context; the structure owns a TP4 workspace and binds one physical eight-row request with
    1..8 valid rows at the tail.
    """
    if structure == "module-pipeline":
        if weights is not None or tp_context is not None:
            raise ValueError(
                "module-pipeline accepts prepared attention and moe runners"
            )
        if attention_config is not None or moe_config is not None:
            raise ValueError("module-pipeline runners carry their own configuration")
        from inference.high_tps.msa_v1 import mega_moe
        from inference.high_tps.msa_v1 import moe as non_mega_moe
        from inference.high_tps.msa_v1.attention.interface import AttentionRunner
        from inference.high_tps.msa_v1.decode_layer.backends.module_pipeline import ModulePipeline

        runners = (mega_moe.MoeDp2Tp8Runner, non_mega_moe.MoeDp2Tp8Runner)
        if not isinstance(attention, AttentionRunner) or not isinstance(moe, runners):
            raise TypeError("module-pipeline requires an AttentionRunner and a MoeDp2Tp8Runner")
        if attention.device != moe.device:
            raise ValueError("Attention and MoE runners must use the same device")
        return ModulePipeline(attention, moe)
    if structure == "whole-kernel":
        if attention is not None or moe is not None:
            raise ValueError("whole-kernel does not accept submodule runners")
        if not isinstance(weights, DecodeLayerWeights):
            raise TypeError("whole-kernel requires DecodeLayerWeights")
        from inference.high_tps.msa_v1.attention.interface import AttentionConfig
        from inference.high_tps.msa_v1.deprecated.layer_tp4_mega.whole_kernel import WholeKernel
        from inference.high_tps.msa_v1.deprecated.moe_tp4.interface import MoeConfig

        return WholeKernel(
            weights=weights,
            tp_context=tp_context,
            attention_config=(
                AttentionConfig() if attention_config is None else attention_config
            ),
            moe_config=MoeConfig() if moe_config is None else moe_config,
        )
    raise ValueError("structure must be 'module-pipeline' or 'whole-kernel'")
