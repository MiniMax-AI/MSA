"""Logical, rank-local TP8 weights of a dense-layer MLP (MiniMax-M3.1 layers 0-2, intermediate 12288)."""

from dataclasses import dataclass, fields

import torch

HIDDEN = 6144
# One rank's share of the 12288-channel intermediate.
TP8_INTERMEDIATE = 1536


@dataclass(frozen=True)
class DenseMlpTp8Weights:
    """Contiguous CUDA weights of one TP8 rank: FC1 concatenates this rank's gate rows then its up rows.

    Scales are logical row-major UE8M0 arrays (one per 32 K values), not hardware-swizzled storage. All tensors
    must remain immutable while a runner or graph uses them.
    """

    fc1_weight: torch.Tensor
    fc1_weight_sf: torch.Tensor
    fc2_weight: torch.Tensor
    fc2_weight_sf: torch.Tensor

    def validate(self):
        i = TP8_INTERMEDIATE
        contracts = (
            ((2 * i, HIDDEN), torch.float8_e4m3fn),
            ((2 * i, HIDDEN // 32), torch.uint8),
            ((HIDDEN, i), torch.float8_e4m3fn),
            ((HIDDEN, i // 32), torch.uint8),
        )
        device = self.fc1_weight.device
        for field, (shape, dtype) in zip(fields(self), contracts):
            tensor = getattr(self, field.name)
            if (
                tensor.shape != shape
                or tensor.dtype != dtype
                or not tensor.is_cuda
                or tensor.device != device
                or not tensor.is_contiguous()
                or tensor.requires_grad
                or tensor.data_ptr() % 16
            ):
                raise ValueError(
                    f"{field.name} must be aligned contiguous CUDA {dtype} {shape} on {device}, without gradients"
                )
        return device


@torch.no_grad()
def shard_tp8_dense_weights(rank, *, gate_up_weight, gate_up_weight_sf, down_weight, down_weight_sf):
    """Slice the full logical weights (gate_up [2 x 12288, 6144]: all gate rows then all up rows; down
    [6144, 12288]; row-major UE8M0 scales) for one TP8 rank: rank r owns intermediate channels
    [1536 r, 1536 r + 1536) of both FC1 halves and the matching FC2 columns."""
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("weight sharding is not allowed during capture")
    if type(rank) is not int or not 0 <= rank < 8:
        raise ValueError("rank must be an integer in [0, 8)")
    i, full = TP8_INTERMEDIATE, 8 * TP8_INTERMEDIATE
    begin, end = rank * i, (rank + 1) * i

    def fc1(tensor):
        if tensor.shape[0] != 2 * full:
            raise ValueError("gate_up weights must hold 24576 gate+up rows")
        return torch.cat((tensor[begin:end], tensor[full + begin : full + end])).contiguous()

    return DenseMlpTp8Weights(
        fc1_weight=fc1(gate_up_weight),
        fc1_weight_sf=fc1(gate_up_weight_sf),
        fc2_weight=down_weight[:, begin:end].contiguous(),
        fc2_weight_sf=down_weight_sf[:, begin // 32 : end // 32].contiguous(),
    )
