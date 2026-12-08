"""Sparse Func scheduling on the shared MSA v2 GEMM pipeline."""

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline

from msa_v2.indexer.indexer_gemm_sm100 import MsaIndexerGemmSm100


class TreeIndexerGemmSm100(MsaIndexerGemmSm100):
    """Reuse the dense tile epilogue and visit only planned physical K tiles.

    ``tree`` is ``(tile_counts, tile_indices, block_masks, local_positions)``,
    optionally followed by per-(query, tile) compact slot bases. Score and block
    LSE rows are packed via ``score_row_layout``; with slot bases, branched rows
    also pack discontiguous visible intervals densely within each row.
    """

    def __init__(self, **kwargs):
        super().__init__(tree_mode=True, **kwargs)

    @cute.jit
    def _tree_math_tiles(
        self,
        math_wg: cutlass.Int32,
        q_valid: cutlass.Boolean,
        q_start: cutlass.Int32,
        q_local: cutlass.Int32,
        q_head: cutlass.Int32,
        row_visible_k: cutlass.Int32,
        num_full_k_tiles: cutlass.Int32,
        num_k_tiles: cutlass.Int32,
        acc_tile_offset: cutlass.Int32,
        sm_scale_log2e: cutlass.Float32,
        acc_pipe,
        tmem_tiled_copy: cute.TiledCopy,
        tmem_load_reduce_atom: cute.CopyAtom,
        tTR_tAcc_staged: cute.Tensor,
        tTR_rAcc: cute.Tensor,
        tTR_rBlockMax: cute.Tensor,
        mTopkScore: cute.Tensor,
        mBlockLseLog2: cute.Tensor,
        score_row_layout,
        tree: tuple,
    ) -> tuple[cutlass.Float32, cutlass.Float32]:
        partial_l = cutlass.Float32(0.0)
        partial_m = cutlass.Float32(float("-inf"))
        q_cluster = q_local // self.q_per_cluster
        row_score_base = cutlass.Int64(0)
        if q_valid:
            row_score_base = self._score_row_base(
                score_row_layout, q_start + q_local
            )
        # All consumers advance over the same compact tile sequence as the MMA.
        for slot in cutlass.range(math_wg, num_k_tiles, self.num_math_wgs):
            absolute_tile = acc_tile_offset + slot
            state = pipeline.PipelineState(
                self.acc_stages,
                absolute_tile,
                absolute_tile % self.acc_stages,
                (absolute_tile // self.acc_stages) & 1,
            )
            acc_pipe.consumer_wait(state)
            tAcc = tTR_tAcc_staged[(None, None, None, None, state.index)]
            if cutlass.const_expr(self.use_tmem_load_reduce):
                for block in cutlass.range_constexpr(self.blocks_per_n):
                    cute.copy_atom_call(
                        tmem_load_reduce_atom,
                        tAcc[(None, block, 0, 0)],
                        (tTR_rAcc[(None, block, 0, 0)], tTR_rBlockMax[(None, block)]),
                    )
            else:
                cute.copy(tmem_tiled_copy, tAcc, tTR_rAcc)
            cute.arch.fence_view_async_tmem_load()
            with cute.arch.elect_one():
                acc_pipe.consumer_release(state)
            physical_tile = tree[1][(q_cluster, slot)]
            if q_valid:
                compact_slot_base = None
                if cutlass.const_expr(len(tree) > 4 and tree[4] is not None):
                    compact_slot_base = tree[4][(q_local, physical_tile)]
                if slot < num_full_k_tiles:
                    partial_l, partial_m = self._reduce_full_acc_tile(
                        self.use_tmem_load_reduce,
                        False,
                        q_start,
                        q_local,
                        q_head,
                        physical_tile,
                        sm_scale_log2e,
                        tTR_rAcc,
                        tTR_rBlockMax,
                        mTopkScore,
                        mBlockLseLog2,
                        row_score_base,
                        partial_l,
                        partial_m,
                        compact_slot_base,
                    )
                else:
                    mask = cutlass.Uint32(tree[2][(q_local, physical_tile)])
                    partial_l, partial_m = self._reduce_acc_tile(
                        True,
                        False,
                        False,
                        q_start,
                        q_local,
                        q_head,
                        physical_tile,
                        physical_tile * self.n_block_size,
                        row_visible_k,
                        sm_scale_log2e,
                        tTR_rAcc,
                        tTR_rBlockMax,
                        mTopkScore,
                        mBlockLseLog2,
                        row_score_base,
                        partial_l,
                        partial_m,
                        block_mask=mask,
                        compact_slot_base=compact_slot_base,
                    )
        return partial_l, partial_m
