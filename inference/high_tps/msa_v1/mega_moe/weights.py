"""Logical, rank-local TP8 weights."""

from dataclasses import dataclass, fields

import torch

# One rank's share of the 3072-channel intermediate.
TP8_INTERMEDIATE = 384


@dataclass(frozen=True)
class MoeTp8Weights:
    """Contiguous CUDA weights of one TP8 rank; FC1 concatenates gate then up rows.

    Scales are logical row-major arrays, not hardware-swizzled storage.
    FC2 alpha excludes the routing multiplier.
    All tensors must remain immutable while a runner or graph uses them.
    """

    router_weight: torch.Tensor
    router_correction_bias: torch.Tensor
    shared_fc1_weight: torch.Tensor
    shared_fc1_weight_sf: torch.Tensor
    shared_fc2_weight: torch.Tensor
    shared_fc2_weight_sf: torch.Tensor
    routed_fc1_weight: torch.Tensor
    routed_fc1_weight_sf: torch.Tensor
    routed_fc1_alpha: torch.Tensor
    routed_fc2_weight: torch.Tensor
    routed_fc2_weight_sf: torch.Tensor
    routed_fc2_alpha: torch.Tensor

    def validate(self):
        i = TP8_INTERMEDIATE
        contracts = (
            ((128, 6144), torch.float32),
            ((128,), torch.float32),
            ((2 * i, 6144), torch.float8_e4m3fn),
            ((2 * i, 192), torch.uint8),
            ((6144, i), torch.float8_e4m3fn),
            ((6144, i // 32), torch.uint8),
            ((128, 2 * i, 3072), torch.uint8),
            ((128, 2 * i, 384), torch.float8_e4m3fn),
            ((128,), torch.float32),
            ((128, 6144, i // 2), torch.uint8),
            ((128, 6144, i // 16), torch.float8_e4m3fn),
            ((128,), torch.float32),
        )
        device = self.router_weight.device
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
        for tensor in (self.routed_fc1_alpha, self.routed_fc2_alpha):
            if not bool((torch.isfinite(tensor) & (tensor > 0)).all()):
                raise ValueError("routed alpha must be finite and positive")
        return device


@torch.no_grad()
def shard_tp8_weights(rank, **weights):
    """Slice full-intermediate (3072-channel) logical weights for one TP8 rank.

    FC1 rows are all gate rows followed by all up rows; rank r owns intermediate
    channels [384r, 384r+384) of both halves and the matching FC2 columns.
    """
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("weight sharding is not allowed during capture")
    if type(rank) is not int or not 0 <= rank < 8:
        raise ValueError("rank must be an integer in [0, 8)")
    i, full = TP8_INTERMEDIATE, 8 * TP8_INTERMEDIATE
    begin, end = rank * i, (rank + 1) * i

    def fc1(tensor):
        if tensor.shape[-2] != 2 * full:
            raise ValueError("FC1 weights must hold 6144 gate+up rows")
        return torch.cat(
            (tensor[..., begin:end, :], tensor[..., full + begin : full + end, :]), dim=-2
        ).contiguous()

    def fc2(tensor, per_byte):
        if tensor.shape[-1] * per_byte != full:
            raise ValueError("FC2 weights must cover the 3072-channel intermediate")
        return tensor[..., begin // per_byte : end // per_byte].contiguous()

    result = dict(weights)
    for name in (
        "shared_fc1_weight",
        "shared_fc1_weight_sf",
        "routed_fc1_weight",
        "routed_fc1_weight_sf",
    ):
        result[name] = fc1(weights[name])
    result["shared_fc2_weight"] = fc2(weights["shared_fc2_weight"], 1)
    result["shared_fc2_weight_sf"] = fc2(weights["shared_fc2_weight_sf"], 32)
    result["routed_fc2_weight"] = fc2(weights["routed_fc2_weight"], 2)
    result["routed_fc2_weight_sf"] = fc2(weights["routed_fc2_weight_sf"], 16)
    return MoeTp8Weights(**result)
