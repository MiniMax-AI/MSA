"""Build reusable device-side LPT task metadata for the MSA Indexer."""

from typing import Optional

import cutlass
import cutlass.cute as cute
import cuda.bindings.driver as cuda

from msa_v2._common.utils import warp_prefix_sum


class MsaIndexerScheduleSm100:
    """Expand varlen metadata into the persistent K1 task order."""

    def __init__(self, *, q_per_cluster: int = 16, q_per_topk_cta: int = 2):
        if q_per_cluster != 16 or q_per_topk_cta not in (2, 4):
            raise ValueError("Indexer schedule requires K1 query tiles of 16 and K2 of 2/4")
        self.q_per_cluster = q_per_cluster
        self.q_per_topk_cta = q_per_topk_cta
        self.threads_per_cta = cute.arch.WARP_SIZE

    @cute.jit
    def __call__(
        self,
        mCuSeqlensQ: cute.Tensor,
        mCuSeqlensK: cute.Tensor,
        mTaskBatchIdx: cute.Tensor,
        mTaskQClusterBegin: cute.Tensor,
        mTopkTaskBatchIdx: cute.Tensor,
        mTopkTaskQLocalBegin: cute.Tensor,
        batch: cutlass.Int32,
        num_task_slots: cutlass.Int32,
        num_topk_task_slots: cutlass.Int32,
        mFragmentIndices: Optional[cute.Tensor] = None,
        stream: cuda.CUstream = None,
    ):
        self.kernel(
            mCuSeqlensQ,
            mCuSeqlensK,
            mTaskBatchIdx,
            mTaskQClusterBegin,
            mTopkTaskBatchIdx,
            mTopkTaskQLocalBegin,
            batch,
            num_task_slots,
            num_topk_task_slots,
            mFragmentIndices,
        ).launch(
            grid=(1, 1, 1),
            block=(self.threads_per_cta, 1, 1),
            stream=stream,
            min_blocks_per_mp=1,
        )
    @cute.jit
    def _lpt_lane_metadata(
        self,
        mCuSeqlensQ: cute.Tensor,
        mCuSeqlensK: cute.Tensor,
        batch: cutlass.Int32,
        mFragmentIndices: Optional[cute.Tensor],
    ) -> tuple[cutlass.Int32, cutlass.Int32, cutlass.Int32]:
        """Sort up to 31 fragments by descending K span."""

        lane_idx = cute.arch.lane_idx()
        lane_batch_idx = lane_idx
        num_q_clusters = cutlass.Int32(0)
        num_topk_tasks = cutlass.Int32(0)
        priority = cutlass.Int32(-1)
        if lane_idx < cutlass.Int32(cute.arch.WARP_SIZE - 1) and lane_idx < batch:
            seq_q = (
                mCuSeqlensQ[lane_idx + cutlass.Int32(1)]
                - mCuSeqlensQ[lane_idx]
            )
            num_q_clusters = cute.ceil_div(seq_q, self.q_per_cluster)
            num_topk_tasks = cute.ceil_div(seq_q, self.q_per_topk_cta)
            k_start_idx = (
                lane_idx
                if cutlass.const_expr(mFragmentIndices is None)
                else mFragmentIndices[lane_idx]
            )
            priority = (
                mCuSeqlensK[lane_idx + cutlass.Int32(1)]
                - mCuSeqlensK[k_start_idx]
            )

        for sort_span in (2, 4, 8, 16, 32):
            sort_stride = sort_span // 2
            while sort_stride > 0:
                partner_lane = lane_idx ^ cutlass.Int32(sort_stride)
                partner_priority = cute.arch.shuffle_sync(priority, partner_lane)
                partner_batch_idx = cute.arch.shuffle_sync(
                    lane_batch_idx,
                    partner_lane,
                )
                partner_num_q_clusters = cute.arch.shuffle_sync(
                    num_q_clusters,
                    partner_lane,
                )
                partner_num_topk_tasks = cute.arch.shuffle_sync(
                    num_topk_tasks,
                    partner_lane,
                )
                self_precedes_partner = priority > partner_priority
                if priority == partner_priority:
                    self_precedes_partner = lane_batch_idx < partner_batch_idx
                lane_is_lower = (
                    lane_idx // cutlass.Int32(sort_stride)
                ) % cutlass.Int32(2) == cutlass.Int32(0)
                sort_descending = (
                    lane_idx // cutlass.Int32(sort_span)
                ) % cutlass.Int32(2) == cutlass.Int32(0)
                keep_self = self_precedes_partner == (
                    lane_is_lower == sort_descending
                )
                if not keep_self:
                    priority = partner_priority
                    lane_batch_idx = partner_batch_idx
                    num_q_clusters = partner_num_q_clusters
                    num_topk_tasks = partner_num_topk_tasks
                sort_stride //= 2
        return lane_batch_idx, num_q_clusters, num_topk_tasks

    @cute.kernel
    def kernel(
        self,
        mCuSeqlensQ: cute.Tensor,
        mCuSeqlensK: cute.Tensor,
        mTaskBatchIdx: cute.Tensor,
        mTaskQClusterBegin: cute.Tensor,
        mTopkTaskBatchIdx: cute.Tensor,
        mTopkTaskQLocalBegin: cute.Tensor,
        batch: cutlass.Int32,
        num_task_slots: cutlass.Int32,
        num_topk_task_slots: cutlass.Int32,
        mFragmentIndices: Optional[cute.Tensor],
    ):
        lane_idx = cute.arch.lane_idx()
        lpt_lane_batch_idx = lane_idx
        lpt_num_q_clusters = cutlass.Int32(0)
        lpt_num_topk_tasks = cutlass.Int32(0)
        if batch <= cutlass.Int32(cute.arch.WARP_SIZE - 1):
            (
                lpt_lane_batch_idx,
                lpt_num_q_clusters,
                lpt_num_topk_tasks,
            ) = self._lpt_lane_metadata(
                mCuSeqlensQ, mCuSeqlensK, batch, mFragmentIndices
            )

        task_cursor = cutlass.Int32(0)
        topk_task_cursor = cutlass.Int32(0)
        batch_group_begin = cutlass.Int32(0)
        while batch_group_begin < batch:
            lane_batch_idx = lpt_lane_batch_idx
            num_q_clusters = lpt_num_q_clusters
            num_topk_tasks = lpt_num_topk_tasks
            if batch > cutlass.Int32(cute.arch.WARP_SIZE - 1):
                lane_batch_idx = batch_group_begin + lane_idx
                num_q_clusters = cutlass.Int32(0)
                num_topk_tasks = cutlass.Int32(0)
                if (
                    lane_idx < cutlass.Int32(cute.arch.WARP_SIZE - 1)
                    and lane_batch_idx < batch
                ):
                    seq_q = (
                        mCuSeqlensQ[lane_batch_idx + cutlass.Int32(1)]
                        - mCuSeqlensQ[lane_batch_idx]
                    )
                    num_q_clusters = cute.ceil_div(seq_q, self.q_per_cluster)
                    num_topk_tasks = cute.ceil_div(
                        seq_q,
                        self.q_per_topk_cta,
                    )

            num_q_clusters_cumulative = warp_prefix_sum(num_q_clusters, lane_idx)
            task_begin = task_cursor + num_q_clusters_cumulative - num_q_clusters
            for q_cluster_rank in cutlass.range(num_q_clusters, unroll=1):
                task_idx = task_begin + q_cluster_rank
                q_cluster_idx = (
                    num_q_clusters - cutlass.Int32(1) - q_cluster_rank
                )
                mTaskBatchIdx[task_idx] = lane_batch_idx
                mTaskQClusterBegin[task_idx] = q_cluster_idx * cutlass.Int32(
                    self.q_per_cluster
                )

            num_topk_tasks_cumulative = warp_prefix_sum(num_topk_tasks, lane_idx)
            topk_task_begin = (
                topk_task_cursor
                + num_topk_tasks_cumulative
                - num_topk_tasks
            )
            for topk_task_rank in cutlass.range(num_topk_tasks, unroll=1):
                topk_task_idx = topk_task_begin + topk_task_rank
                mTopkTaskBatchIdx[topk_task_idx] = lane_batch_idx
                q_pair_rank = (
                    num_topk_tasks - cutlass.Int32(1) - topk_task_rank
                )
                mTopkTaskQLocalBegin[topk_task_idx] = (
                    q_pair_rank * cutlass.Int32(self.q_per_topk_cta)
                )

            tasks_in_group = cute.arch.shuffle_sync(
                num_q_clusters_cumulative,
                cute.arch.WARP_SIZE - 1,
            )
            task_cursor += tasks_in_group
            topk_tasks_in_group = cute.arch.shuffle_sync(
                num_topk_tasks_cumulative,
                cute.arch.WARP_SIZE - 1,
            )
            topk_task_cursor += topk_tasks_in_group
            if batch <= cutlass.Int32(cute.arch.WARP_SIZE - 1):
                batch_group_begin = batch
            else:
                batch_group_begin += cutlass.Int32(cute.arch.WARP_SIZE - 1)

        padding_task_idx = task_cursor + lane_idx
        while padding_task_idx < num_task_slots:
            mTaskBatchIdx[padding_task_idx] = cutlass.Int32(-1)
            mTaskQClusterBegin[padding_task_idx] = cutlass.Int32(0)
            padding_task_idx += cutlass.Int32(cute.arch.WARP_SIZE)

        padding_topk_task_idx = topk_task_cursor + lane_idx
        while padding_topk_task_idx < num_topk_task_slots:
            mTopkTaskBatchIdx[padding_topk_task_idx] = cutlass.Int32(-1)
            mTopkTaskQLocalBegin[padding_topk_task_idx] = cutlass.Int32(0)
            padding_topk_task_idx += cutlass.Int32(cute.arch.WARP_SIZE)


__all__ = ["MsaIndexerScheduleSm100"]
