"""Communication state of the non-mega MoE shared by the plans of every request layout."""

from inference.high_tps.msa_v1.common import moe_runtime
from inference.high_tps.msa_v1.moe._build import FAMILY
from inference.high_tps.msa_v1.moe.dispatch import MAX_GROUP_REQUESTS

GROUP_RANKS = moe_runtime.GROUP_RANKS


class MoeDp2Tp8Context(moe_runtime.Dp2Tp8Context):
    """Collectively created resources of sequential non-mega MoE plans of any request layout.

    Ranks 4g..4g+3 of the eight-rank group form data-parallel group g. Each kernel's IPC workspace
    is created collectively by the first plan that uses it (the one-request kernel keeps one per
    group holding the request). Plans share one output buffer of 8 * MAX_GROUP_REQUESTS rows (zeroed
    once); each call overwrites its group's leading rows. Call close on every rank after all uses
    and graphs have finished. A context must not be shared by concurrent streams: plans share its
    output and IPC workspaces only under serialized calls (every rank, the same order, one stream),
    the documented exception to the repository rule that plans do not share a writable workspace.
    """

    family = FAMILY
    max_group_requests = MAX_GROUP_REQUESTS


def create_moe_dp2tp8_context(*, group=None, group_id):
    """Create the non-mega MoE resources collectively on each rank's current CUDA device."""
    return MoeDp2Tp8Context(group=group, group_id=group_id)
