"""Per-rank weights of the decode runtime.

:class:`PreshardedWeights` reads the preshard of the target checkpoint for one tensor-parallel group (16 ranks by default,
8 ranks with ``world_size=8``; ``F`` below is the rank's slice of the 5120-wide expert intermediate dimension, 320 on 16
ranks and 640 on 8), one directory per layer:

* ``layerLL/rankRR.safetensors`` -- ``ia.<name>``: the plan tensors of the sparse attention half of layer ``LL`` for
  rank ``RR`` (16 ranks: the indexer tensors on rank 0, the attention tensors on ranks 1..15; 8 ranks: the attention
  tensors of the rank's 16 heads, ``wq [4096, 7168]``, ``wk [256, 7168]`` replicated, ``wo [7168, 3072]``, and the index
  tensors of its two index heads, ``idx_wq [256, 7168]`` for heads ``2 RR, 2 RR + 1``, ``idx_wk [128, 7168]`` replicated,
  with their scales and norm weights, on every rank); ``moe.<name>`` (sparse layers):
  the norm, router and routing bias of its MoE half and the rank's slice of the MXFP8 shared expert (``norm_weight``,
  ``router``, ``bias``, ``sh_gate_up [2 F, 7168]``, ``sh_gate_up_scales``, ``sh_down [7168, F]``, ``sh_down_scales``;
  other ``moe.*`` keys of the file are not read).
* ``layerLL/dmoe_rankRR.safetensors`` -- for a layer with a dense FFN: ``norm_weight`` and the rank's slices of the
  dense FFN cut into ``n`` expert-shaped pieces (``gate_up`` / ``gate_up_scales`` / ``down`` / ``down_scales`` with
  ``n`` leading rows). The loader serves the dense FFN as an MoE block: the pieces become experts ``0 .. n - 1`` with
  router weights 0 and routing bias 1, so every token selects exactly these experts with equal weight, and every
  other expert as well as the shared expert is zero. The preshard folds the factor of the equal routing weights into
  the down-projection scales, which makes the block equal to the dense FFN.
* ``layerLL/nvmoe_rankRR.safetensors`` -- for a sparse layer: its NVFP4 routed experts for rank ``RR``, byte slices of
  the checkpoint tensors at ``[F RR, F RR + F)`` of the intermediate dimension: ``moe.gate_up`` uint8
  ``[384, 2 F, 3584]`` (rows ``[gate slice; up slice]``) and ``moe.down`` uint8 ``[384, 7168, F / 2]``, two E2M1 codes
  per byte; their E4M3 block scales ``moe.gate_up_scales`` uint8 ``[384, 2 F, 448]`` and ``moe.down_scales`` uint8
  ``[384, 7168, F / 16]``, one per 16 elements; ``moe.gate_up_global`` / ``moe.down_global`` FP32 ``[384]``, per expert
  the global scale of gate and up, and of down (replicated on every rank). The loader serves them as ``gate_up_fp4``,
  ``gate_up_fp4_scales``, ``down_fp4``, ``down_fp4_scales``, ``gate_up_global`` and ``down_global``. The loader also
  serves the optional FP32 ``[384]`` tensor ``moe.down_input_global`` as ``down_input_global``. TP7 requires this checkpoint
  scale for NVFP4 layers. On 16 ranks a missing scale defaults to 16.0 for each expert and the loader warns once.
* ``head/rankRR.safetensors`` -- ``lm_head_shard`` (the rank's vocabulary rows: 12504 on 16 ranks, 25008 on 8) and
  ``norm_gamma`` (final norm).
* ``common.safetensors`` -- ``embed_table`` (the replicated embedding table).

Tensors are read onto ``device`` on access, one layer at a time (the kernel modules re-lay them out at plan time). A
``rankRR`` or ``nvmoe_rankRR`` file of a sparse layer that lacks one of its required ``moe.*`` keys is rejected
with a ``ValueError`` naming the file.

The MTP mode also needs the DSpark draft checkpoint, a separate directory (``draft_dir``: ``config.json``,
``model.safetensors.index.json`` and its safetensors files). :class:`DraftCheckpoint` reads it; the runtime slices it into one
rank's plan tensors with :func:`inference.high_tps.msa_v2.tp16.dspark_draft.draft_plan_tensors` (on 8 ranks
:func:`inference.high_tps.msa_v2.tp8.dspark_draft_tp8.draft_plan_tensors`).
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Protocol

import torch

from inference.high_tps.msa_v2.runtime.config import WORLD_SIZE, WORLD_SIZES, DraftConfig, ModelConfig

EXPERTS = 384
INTERMEDIATE = 5120  # routed and shared expert intermediate size
F_SLICE = INTERMEDIATE // WORLD_SIZE  # intermediate columns of one rank on 16 ranks (f_slice(world_size) in general)
SCALE_GROUP = 32  # MXFP8 scale group
# The ``moe.<name>`` tensors a sparse layer takes from ``rankRR``, and the ``nvmoe_rankRR`` keys with the plan names
# they are served under.
_MOE_COMMON = ("norm_weight", "router", "bias", "sh_gate_up", "sh_gate_up_scales", "sh_down", "sh_down_scales")
_NVFP4_NAMES = {"gate_up": "gate_up_fp4", "gate_up_scales": "gate_up_fp4_scales", "down": "down_fp4",
                "down_scales": "down_fp4_scales", "gate_up_global": "gate_up_global", "down_global": "down_global"}


def f_slice(world_size: int = WORLD_SIZE) -> int:
    """Routed and shared intermediate columns of one rank: 320 on 16 ranks, 640 on 8."""

    if world_size not in WORLD_SIZES:
        raise ValueError(f"world_size must be one of {WORLD_SIZES}")
    return INTERMEDIATE // world_size


def _safe_open(path: Path, device: torch.device):
    try:
        from safetensors import safe_open
    except ImportError as exc:  # pragma: no cover - dependency of the runtime extra
        raise ImportError("the decode runtime reads safetensors files; install the 'runtime' extra") from exc
    return safe_open(str(path), framework="pt", device=str(device))


def read_tensors(path: Path, device: torch.device, prefix: str = "", names: tuple[str, ...] | None = None) -> dict[str, torch.Tensor]:
    """The tensors of one safetensors file whose key starts with ``prefix`` (the prefix removed), optionally only ``names``."""

    out = {}
    with _safe_open(path, device) as f:
        for key in f.keys():
            if key.startswith(prefix) and (names is None or key[len(prefix):] in names):
                out[key[len(prefix):]] = f.get_tensor(key)
    return out


def _moe_tensors(path: Path, device: torch.device, names: tuple[str, ...],
                 optional: tuple[str, ...] = ()) -> dict[str, torch.Tensor]:
    """Read the required and optional MoE tensors from one preshard."""

    tensors = read_tensors(path, device, "moe.", names + optional)
    missing = [f"moe.{name}" for name in names if name not in tensors]
    if missing:
        raise ValueError(f"{path} lacks {', '.join(missing)}")
    return tensors


class WeightSource(Protocol):
    """The per-rank weights the decode runtime plans its modules with. ``draft()`` (MTP mode) maps the names of the
    DSpark draft checkpoint, without the ``language_model.model.dspark.`` prefix, to the full unsharded tensors."""

    def ia(self, layer: int) -> dict[str, torch.Tensor]: ...
    def moe(self, layer: int) -> dict[str, torch.Tensor]: ...
    def head(self) -> dict[str, torch.Tensor]: ...
    def embed_table(self) -> torch.Tensor: ...
    def draft_config(self) -> DraftConfig: ...
    def draft(self) -> Mapping[str, torch.Tensor]: ...


class PreshardedWeights:
    """The preshard of the target checkpoint for one rank of a ``world_size`` group (see the module docstring for the
    file layout)."""

    def __init__(self, weights_dir: str | Path, rank: int, device: torch.device, model: ModelConfig | None = None,
                 draft_dir: str | Path | None = None, world_size: int = WORLD_SIZE, index_rank: int = 0) -> None:
        if world_size not in WORLD_SIZES:
            raise ValueError(f"world_size must be one of {WORLD_SIZES}")
        if not 0 <= rank < world_size:
            raise ValueError(f"rank must lie in [0, {world_size})")
        if not 0 <= index_rank < world_size or (index_rank and world_size != 16):
            raise ValueError("index_rank must lie in [0, 16) on 16 ranks and be 0 on 8")
        self.root = Path(weights_dir)
        self.draft_dir = Path(draft_dir) if draft_dir is not None else None
        self.rank = rank
        self.world_size = world_size
        self.index_rank = index_rank
        # The layer files are those of the logical rank; the head shard is the process's own.
        self.role = (rank - index_rank) % world_size
        self.device = torch.device(device)
        self.model = model or ModelConfig()
        self._warned_missing_down_input_global = False

    def validate_layout(self, world_size: int, index_rank: int) -> None:
        if self.world_size != world_size:
            raise ValueError(f"the weights are presharded for {self.world_size} ranks, the engine runs on {world_size}")
        if self.index_rank != index_rank:
            raise ValueError(f"the weights are read for index rank {self.index_rank}, the engine runs index rank {index_rank}")

    def _layer_file(self, layer: int, stem: str = "rank") -> Path:
        return self.root / f"layer{layer:02d}" / f"{stem}{self.role:02d}.safetensors"

    def ia(self, layer: int) -> dict[str, torch.Tensor]:
        """Plan tensors of the sparse attention half (``input_gamma`` and the rank's indexer and / or attention tensors)."""

        tensors = read_tensors(self._layer_file(layer), self.device, "ia.")
        if self.world_size == 16 and self.role != 0:
            tensors.pop("idx_compress_query", None)
        return tensors

    def moe(self, layer: int) -> dict[str, torch.Tensor]:
        """Plan tensors of the MoE half: for a sparse layer the norm, router, bias and MXFP8 shared expert of ``rankRR``
        with the NVFP4 routed experts of ``nvmoe_rankRR``; a dense FFN layer is expanded into its MoE form."""

        if layer not in self.model.dense_ffn_layers:
            tensors = _moe_tensors(self._layer_file(layer), self.device, _MOE_COMMON)
            path = self._layer_file(layer, "nvmoe_rank")
            routed = _moe_tensors(path, self.device, tuple(_NVFP4_NAMES), optional=("down_input_global",))
            if self.world_size == 16 and "down_input_global" not in routed:
                if not self._warned_missing_down_input_global:
                    logging.getLogger(__name__).warning(
                        "%s lacks moe.down_input_global. Using 16.0 for shards missing this scale.", path
                    )
                    self._warned_missing_down_input_global = True
                routed["down_input_global"] = torch.full((EXPERTS,), 16.0, dtype=torch.float32, device=self.device)
            tensors.update({_NVFP4_NAMES.get(k, k): v for k, v in routed.items()})
            return tensors
        return dense_ffn_as_moe(read_tensors(self._layer_file(layer, "dmoe_rank"), self.device), self.model.hidden, self.device,
                                compact=self.world_size == 8)

    def head(self) -> dict[str, torch.Tensor]:
        tensors = read_tensors(self.root / "head" / f"rank{self.rank:02d}.safetensors", self.device)
        return {"lm_head_shard": tensors["lm_head_shard"], "norm_gamma": tensors["norm_gamma"]}

    def embed_table(self) -> torch.Tensor:
        return read_tensors(self.root / "common.safetensors", self.device, names=("embed_table",))["embed_table"]

    def _require_draft(self) -> Path:
        if self.draft_dir is None:
            raise ValueError("the MTP mode needs the DSpark draft checkpoint (draft_dir)")
        return self.draft_dir

    def draft_config(self) -> DraftConfig:
        return DraftConfig.from_dir(self._require_draft())

    def draft(self) -> Mapping[str, torch.Tensor]:
        return DraftCheckpoint(self._require_draft())


class StackLayerArgs:
    """The per-layer plan arguments of a layer stack, made on access so that one layer's tensors are alive at a time:
    the attention-half tensors, the MoE-half tensors among ``moe_names`` that the layer's weights carry (the NVFP4 set
    of a sparse layer, the MXFP8 set of a dense-FFN layer) and the layer's ``idx_lookahead``."""

    def __init__(self, weights: WeightSource, model: ModelConfig, moe_names: tuple[str, ...]) -> None:
        self.weights, self.model, self.moe_names = weights, model, tuple(moe_names)

    def __len__(self) -> int:
        return self.model.num_layers

    def __getitem__(self, layer: int) -> dict:
        if not 0 <= layer < self.model.num_layers:
            raise IndexError(layer)
        moe = self.weights.moe(layer)
        if "down_input_global" in self.moe_names and "gate_up_fp4" in moe and moe.get("down_input_global") is None:
            raise ValueError(f"layer {layer}: TP7 NVFP4 routed experts require moe.down_input_global")
        return {**self.weights.ia(layer), **{n: moe[n] for n in self.moe_names if n in moe},
                "idx_lookahead": int(self.model.lookahead_on(layer))}


def dense_ffn_as_moe(pieces: dict[str, torch.Tensor], hidden: int, device: torch.device,
                     compact: bool = False) -> dict[str, torch.Tensor]:
    """The MoE plan tensors of a dense FFN given as ``n`` expert-shaped pieces (``gate_up`` ``[n, 2F, H]`` and so on).

    Pieces become experts ``0 .. n - 1`` (router 0, bias 1: the top-4 selection is exactly these experts with equal
    weights); the other experts and the shared expert are zero. ``F`` is read off the pieces (320 on 16 ranks, 640 on 8).
    The routed tensors carry all 384 expert slots (the 16-rank stack) or, with ``compact``, the ``max(n, 4)`` slots a top-4
    selection needs (the 8-rank stack).
    """

    n = int(pieces["gate_up"].shape[0])
    if not 1 <= n <= 4:
        raise ValueError("a dense FFN is served by one to four expert-shaped pieces")
    f = int(pieces["down"].shape[-1])
    if pieces["gate_up"].shape[1] != 2 * f or f % SCALE_GROUP != 0:
        raise ValueError("the dense FFN pieces must be [n, 2F, H] gate_up and [n, H, F] down with F a multiple of 32")
    slots = max(n, 4) if compact else EXPERTS
    u8 = {"dtype": torch.uint8, "device": device}
    gate_up = torch.zeros(slots, 2 * f, hidden, **u8)
    gate_up_scales = torch.zeros(slots, 2 * f, hidden // SCALE_GROUP, **u8)
    down = torch.zeros(slots, hidden, f, **u8)
    down_scales = torch.zeros(slots, hidden, f // SCALE_GROUP, **u8)
    gate_up[:n], gate_up_scales[:n] = pieces["gate_up"], pieces["gate_up_scales"]
    down[:n], down_scales[:n] = pieces["down"], pieces["down_scales"]
    bias = torch.zeros(EXPERTS, dtype=torch.float32, device=device)
    bias[:n] = 1.0
    return {
        "norm_weight": pieces["norm_weight"],
        "router": torch.zeros(EXPERTS, hidden, dtype=torch.bfloat16, device=device),
        "bias": bias,
        "gate_up": gate_up,
        "gate_up_scales": gate_up_scales,
        "down": down,
        "down_scales": down_scales,
        "sh_gate_up": torch.zeros(2 * f, hidden, **u8),
        "sh_gate_up_scales": torch.zeros(2 * f, hidden // SCALE_GROUP, **u8),
        "sh_down": torch.zeros(hidden, f, **u8),
        "sh_down_scales": torch.zeros(hidden, f // SCALE_GROUP, **u8),
    }


# -- DSpark draft -----------------------------------------------------------------------------------------------------------
_DRAFT_PREFIX = "language_model.model.dspark."


class DraftCheckpoint(Mapping):
    """The tensors of a DSpark draft checkpoint by their names without the ``language_model.model.dspark.`` prefix
    (``fc.weight``, ``layers.0.decoder_layer...``), each read from its safetensors file onto ``device`` on access."""

    def __init__(self, draft_dir: str | Path, device: torch.device = torch.device("cpu")) -> None:
        root = Path(draft_dir)
        weight_map = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
        self._files = {key[len(_DRAFT_PREFIX):]: root / name for key, name in weight_map.items() if key.startswith(_DRAFT_PREFIX)}
        self._device = torch.device(device)

    def __getitem__(self, name: str) -> torch.Tensor:
        with _safe_open(self._files[name], self._device) as f:
            return f.get_tensor(_DRAFT_PREFIX + name)

    def __iter__(self):
        return iter(self._files)

    def __len__(self) -> int:
        return len(self._files)


__all__ = ["DraftCheckpoint", "EXPERTS", "F_SLICE", "PreshardedWeights", "StackLayerArgs", "WeightSource", "dense_ffn_as_moe",
           "f_slice", "read_tensors"]
