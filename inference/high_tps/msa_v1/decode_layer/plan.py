"""Graph-stable execution plan of one decode layer for one request layout."""

import torch


class DecodeLayerPlan:
    """The layer's Attention call on this rank's group (none for a group without requests), then
    its MoE call.

    `output` is this group's next hidden rows [8 n_g, 6144] in the MoE context's shared output,
    overwritten by the next MoE call of any plan of the context; the next layer reads it as its
    layer_input.
    """

    def __init__(self, *, requests, attention, moe):
        self.requests = requests
        self.attention = attention
        self.moe = moe
        self.output = moe.output

    @torch.no_grad()
    def run(self):
        if self.attention is not None:
            self.attention.run()
        return self.moe.run()
