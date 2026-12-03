"""Mega MoE runner: one layer's rank-local TP8 weights, plans for every DP2 request layout."""

import logging

import torch.distributed as dist

from inference.high_tps.msa_v1.common import moe_runtime
from inference.high_tps.msa_v1.mega_moe import locality
from inference.high_tps.msa_v1.mega_moe._build import FAMILY
from inference.high_tps.msa_v1.mega_moe.communication import MoeDp2Tp8Context
from inference.high_tps.msa_v1.mega_moe.dispatch import LOCALITY_VARIANTS, select_kernel
from inference.high_tps.msa_v1.mega_moe.plan import MoeDp2Tp8Plan
from inference.high_tps.msa_v1.mega_moe.weights import MoeTp8Weights

_LOG = logging.getLogger(__name__)
_LOCALITY_KERNELS = frozenset(LOCALITY_VARIANTS.values())


class MoeDp2Tp8Runner(moe_runtime.Dp2Tp8Runner):
    """Own one layer's immutable rank-local TP8 weights, shared by the plans of every request layout.

    With `locality_domains`, calls of 17 to 64 requests run the locality-domain kernel when every
    rank's weights were placed with locality.place_routed_weights on a device that supports locality
    domains; otherwise the runner logs the reason once and keeps the default kernels.
    """

    family = FAMILY
    weights_type = MoeTp8Weights
    context_type = MoeDp2Tp8Context
    plan_type = MoeDp2Tp8Plan

    def __init__(self, *, weights, tp_context, routed_scaling_factor=2.0, locality_domains=False):
        super().__init__(
            weights=weights, tp_context=tp_context, routed_scaling_factor=routed_scaling_factor
        )
        self._locality_requested = bool(locality_domains)
        self._locality_agreed = None
        self._table = None
        self._locality_reason = None
        if self._locality_requested:
            if not locality.locality_domains_supported(self.device):
                self._locality_reason = f"{self.device} does not support locality domains"
            elif not locality.routed_weights_placed(weights):
                self._locality_reason = "the routed weights are not placed by locality domain"
            else:
                self._table = locality.sm_locality_table(self.device)

    @property
    def locality_domains(self):
        """Whether this runner's 17- to 64-request calls use the locality-domain kernel (decided by every
        rank at the first preparation)."""
        return bool(self._locality_agreed)

    def _agree_on_locality(self):
        if self._locality_agreed is not None:
            return
        ready = self._locality_requested and self._table is not None
        votes = [None] * 8
        dist.all_gather_object(votes, (ready, self._locality_reason), group=self.tp_context.group)
        self._locality_agreed = all(vote[0] for vote in votes)
        if self._locality_requested and not self._locality_agreed:
            reasons = sorted({vote[1] for vote in votes if vote[1]})
            _LOG.warning(
                "locality domains requested; using the default mega MoE kernels (%s)",
                "; ".join(reasons) or "not every rank is ready",
            )

    def select_kernel(self, requests):
        return select_kernel(*requests, locality_domains=self.locality_domains)

    def plan_inputs(self, kernel):
        if kernel in _LOCALITY_KERNELS and self._table is not None:
            return (self._table,)
        return ()

    def prepare(self, *, q_len, requests, hidden, residual, kernel=None):
        """Collectively bind this rank's BF16 [8 n_g, 6144] rows of a call of `requests` = (n_0, n_1).

        Data-parallel group g holds n_g requests of eight tokens, request-major; its four ranks
        pass bitwise identical rows. A rank whose group holds no request (only in a call of one
        request) passes [0, 6144] tensors and receives an empty output. `kernel` overrides
        select_kernel's choice with another kernel whose capacity holds the layout. Every rank must
        prepare the same layouts in the same order.
        """
        self._agree_on_locality()
        return super().prepare(
            q_len=q_len, requests=requests, hidden=hidden, residual=residual, kernel=kernel
        )


def create_moe_dp2tp8_runner(
    *, weights, tp_context, routed_scaling_factor=2.0, locality_domains=False
):
    """Bind one layer's rank-local TP8 weights; their FC2 alpha excludes routed_scaling_factor."""
    return MoeDp2Tp8Runner(
        weights=weights,
        tp_context=tp_context,
        routed_scaling_factor=routed_scaling_factor,
        locality_domains=locality_domains,
    )
