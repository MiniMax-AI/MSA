"""Shared independent kernels and buffers for composed Attention backends."""

from dataclasses import dataclass

import torch

from inference.high_tps.msa_v1.attention.plan import ComposedBuffers
from inference.high_tps.msa_v1.deprecated.attention_composed._postprocess import get_postprocess_module


@dataclass
class _Prepared:
    indexer: object
    attention: object
    postprocess: object
    quantize: object


def _rows(plan) -> tuple[int, int]:
    """(computed rows, query rows per request): the q_len valid rows of one request, else all 8 B rows."""
    if plan.batch_size == 1:
        return plan.q_len, plan.q_len
    return 8 * plan.batch_size, 8


class ComposedBase:
    fused_postprocess = False
    cluster_attention = False
    fused_tail = False

    def prepare(self, plan) -> None:
        if self.cluster_attention:
            from inference.high_tps.msa_v1.deprecated.attention_composed_subgraph.cluster8 import (
                BatchDecodeWithPagedKVCacheWrapper,
            )
        else:
            from inference.msa_v1.attention.decode.q8kv4 import (
                BatchDecodeWithPagedKVCacheWrapper,
            )
        from flashinfer.jit.fp8_quantization import gen_mxfp8_quantization_sm100_module

        from inference.msa_v1.indexer.decode.q8kv4 import (
            BatchDecodeIndexerWithPagedKVCacheWrapper,
        )

        scratch = plan.buffers.composed
        if not isinstance(scratch, ComposedBuffers):
            raise ValueError("composed Attention requires preallocated ComposedBuffers")
        batch = plan.batch_size
        if batch > 1 and self.cluster_attention:
            raise ValueError("composed-subgraph Attention serves one request per call")
        # One request computes its q_len valid rows; B > 1 requests compute all 8 physical rows of each
        # request (the leading padded rows of q_len < 8 are computed and ignored; their slot is -1).
        rows, q_per_request = _rows(plan)
        expected = {
            "input_norm": ((rows, 6144), torch.bfloat16),
            "input_quant": ((rows, 6144), torch.float8_e4m3fn),
            "input_scale": ((128 * 192 * ((rows + 127) // 128),), torch.uint8),  # 128x4 layout per 128-row tile
            "projection_output": ((rows, 2560), torch.bfloat16),
            "attention_bf16": ((rows, 16, 128), torch.bfloat16),
            "output_projection_local": ((rows, 6144), torch.bfloat16),
            "tp_sum": ((rows, 6144), torch.bfloat16),
        }
        for name, (shape, dtype) in expected.items():
            tensor = getattr(scratch, name)
            if (
                tensor.shape != shape
                or tensor.dtype != dtype
                or not tensor.is_contiguous()
            ):
                raise ValueError(f"composed.{name} must be contiguous {dtype} {shape}")
        if (
            plan.buffers.output.shape != (8 * batch, 16, 128)
            or plan.buffers.output.dtype != torch.float8_e4m3fn
        ):
            raise ValueError(f"output must be physical FP8 [{8 * batch}, 16, 128]")
        # The 128x4 scale layout: 8192 bytes per 128-row tile of the 8 B physical rows.
        scale_bytes = 8192 * ((8 * batch + 127) // 128)
        if (
            plan.buffers.output_scale.dtype != torch.uint8
            or plan.buffers.output_scale.numel() < scale_bytes
        ):
            raise ValueError(f"output_scale must contain at least {scale_bytes} uint8 bytes")
        if plan.buffers.kv_block_indexes.shape != (8 * batch, 1, 16):
            raise ValueError(f"kv_block_indexes must be physical [{8 * batch}, 1, 16]")
        if plan.cache.indexer_page_table.numel() != plan.cache.kv_indices.numel():
            raise ValueError(
                "Indexer and Attention page tables must have the same capacity"
            )

        indexer = BatchDecodeIndexerWithPagedKVCacheWrapper()
        indexer.plan(
            plan.cache.indexer_page_table.reshape(batch, -1),
            plan.plan_info.kv_segment_lens,
            num_index_heads=1,
            query_length=q_per_request,
        )
        attention = BatchDecodeWithPagedKVCacheWrapper()
        attention.plan(
            plan.buffers.kv_block_indexes[-rows:],
            plan.cache.kv_indices.reshape(batch, -1),
            plan.plan_info.kv_segment_lens,
            q_len_per_req=q_per_request,
            num_q_heads=16,
            num_kv_heads=1,
            num_kv_splits=None if self.cluster_attention else 8,
            sm_scale=plan.runner.config.sm_scale,
            output_mode="mxfp8" if self.cluster_attention else "bf16",
        )
        plan.backend_state = _Prepared(
            indexer=indexer,
            attention=attention,
            postprocess=get_postprocess_module(plan.runner.device.index),
            quantize=gen_mxfp8_quantization_sm100_module().build_and_load(),
        )

    def run(self, plan) -> None:
        from flashinfer.comm import AllReduceFusionPattern, allreduce_fusion
        from flashinfer.gemm import mm_mxfp8
        from flashinfer.norm import gemma_rmsnorm
        from flashinfer.quantization import SfLayout

        state = plan.backend_state
        if state is None:
            raise RuntimeError("prepare() must run before run()")
        weights = plan.runner.weights
        config = plan.runner.config
        scratch = plan.buffers.composed
        buffers = plan.buffers
        cache = plan.cache
        rows, q_per_request = _rows(plan)
        layer_input = plan.layer_input[-rows:]
        q = buffers.q[-rows:]
        qi = buffers.qi[-rows:]
        output = buffers.output[-rows:].reshape(rows, 2048)

        gemma_rmsnorm(
            layer_input,
            weights.input_norm,
            eps=config.input_norm_eps,
            out=scratch.input_norm,
            enable_pdl=config.enable_pdl,
        )
        state.quantize.mxfp8_quantize(
            scratch.input_norm,
            scratch.input_quant,
            scratch.input_scale,
            SfLayout.layout_128x4.value,
            32,
            config.enable_pdl,
        )
        mm_mxfp8(
            scratch.input_quant,
            weights.projection.T,
            scratch.input_scale,
            weights.projection_sf,
            out=scratch.projection_output,
            backend="cute-dsl",
        )
        state.postprocess.postprocess(
            scratch.projection_output,
            weights.q_norm,
            weights.k_norm,
            weights.qi_norm,
            weights.ki_norm,
            plan.cos_sin_cache,
            plan.positions[-rows:],
            plan.slot_mapping[-rows:],
            q,
            qi,
            cache.k,
            cache.v,
            cache.ki,
            cache.k_scale,
            cache.v_scale,
            cache.ki_scale,
            config.head_norm_eps,
            config.k_dequant_scale,
            config.v_dequant_scale,
            config.ki_dequant_scale,
            self.fused_postprocess,
        )
        if not self.fused_postprocess:
            state.postprocess.cache_store(
                scratch.projection_output,
                plan.slot_mapping[-rows:],
                cache.k,
                cache.v,
                cache.ki,
                cache.k_scale,
                cache.v_scale,
                cache.ki_scale,
                config.k_dequant_scale,
                config.v_dequant_scale,
                config.ki_dequant_scale,
            )

        state.indexer.run(
            qi.reshape(plan.batch_size, q_per_request, 1, 128),
            cache.ki[:, 0],
            k_scale=cache.ki_scale[:, 0],
            out=buffers.kv_block_indexes[-rows:].permute(1, 0, 2),
        )
        if self.cluster_attention:
            state.attention._run_cluster(
                q,
                (cache.k, cache.v),
                kv_cache_sf=(cache.k_scale, cache.v_scale),
                cluster_size=8,
                out=output,
                out_scale=buffers.output_scale,
            )
        else:
            state.attention.run(
                q,
                (cache.k, cache.v),
                kv_cache_sf=(cache.k_scale, cache.v_scale),
                out=scratch.attention_bf16,
            )
            state.quantize.mxfp8_quantize(
                scratch.attention_bf16.reshape(rows, 2048),
                output,
                buffers.output_scale,
                SfLayout.layout_128x4.value,
                32,
                config.enable_pdl,
            )

        mm_mxfp8(
            output,
            weights.output_projection.T,
            buffers.output_scale,
            weights.output_projection_sf,
            out=scratch.output_projection_local,
            backend="cute-dsl",
        )
        if self.fused_tail:
            allreduce_fusion(
                input=scratch.output_projection_local,
                workspace=plan.runner.tp_context.composed_workspace,
                pattern=AllReduceFusionPattern.kARResidualRMSNorm,
                launch_with_pdl=config.enable_pdl,
                residual_in=layer_input,
                residual_out=buffers.attention_residual[-rows:],
                norm_out=buffers.post_attention_norm[-rows:],
                rms_gamma=weights.post_attention_norm,
                rms_eps=config.post_attention_norm_eps,
                weight_bias=1.0,
                fp32_acc=True,
            )
        else:
            allreduce_fusion(
                input=scratch.output_projection_local,
                workspace=plan.runner.tp_context.composed_workspace,
                pattern=AllReduceFusionPattern.kAllReduce,
                launch_with_pdl=config.enable_pdl,
                output=scratch.tp_sum,
                fp32_acc=True,
            )
            state.postprocess.residual_postnorm(
                scratch.tp_sum,
                layer_input,
                weights.post_attention_norm,
                buffers.attention_residual[-rows:],
                buffers.post_attention_norm[-rows:],
                config.post_attention_norm_eps,
            )
