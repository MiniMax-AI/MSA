"""Conversion of a 16-rank preshard of the target checkpoint into the 8-rank preshard (:mod:`weights` describes both).

Rank ``r`` of the 8-rank group holds the union of what ranks ``2 r`` and ``2 r + 1`` of the 16-rank group hold, except for
the attention heads, whose 16-rank split (9 / 8 heads over ranks 1..15) does not pair up:

* expert intermediate slices: the 640 columns ``[640 r, 640 r + 640)`` are the two 320-column slices of ranks ``2 r`` and
  ``2 r + 1``. A ``gate_up`` tensor ``[gate slice; up slice]`` of the pair becomes ``[gate a; gate b; up a; up b]``, a
  ``down`` tensor concatenates its columns, the scales follow their tensors, the per-expert global scales are replicated
  (and must agree); the shared expert and the dense-FFN pieces merge the same way;
* ``lm_head_shard``: the 25008 rows are the two 12504-row shards of the pair; ``norm_gamma`` is replicated;
* attention: rank ``r`` holds query heads ``[16 r, 16 r + 16)``; the 16-rank tensors of ranks 1..15 are put back into head
  order (``wq`` rows, ``wo`` columns, their scales) and cut again; the K projection and the norms are replicated;
* the index: rank ``r`` holds index heads ``[2 r, 2 r + 2)`` of the 16-rank group's rank 0 (``idx_wq`` rows and scales);
  the index K projection, its norms and the compression query are replicated;
* the router, its bias, the norm weights, ``input_gamma`` and the embedding table are replicated.

The tensor functions take and return dictionaries of tensors (any device) and are shape-generic; :func:`convert` walks a
preshard directory layer by layer and writes the 8-rank directory with the layout :class:`weights.PreshardedWeights` reads.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from pathlib import Path

import torch

from inference.high_tps.msa_v2.runtime.weights import read_tensors

QUERY_HEADS = 128
INDEX_HEADS = 16
TP16 = 16
TP8 = 8
_ATTENTION = ("wq", "wq_scales", "wk", "wk_scales", "wo", "wo_scales", "q_gamma", "k_gamma")
_INDEX = ("idx_wq", "idx_wq_scales", "idx_wk", "idx_wk_scales", "idx_q_gamma", "idx_k_gamma", "idx_compress_query")
_MOE_REPLICATED = ("norm_weight", "router", "bias")
_NVMOE_GLOBAL = ("gate_up_global", "down_global")


def heads_of_rank_tp16(rank: int) -> range:
    """Query heads of attention rank ``rank`` (1..15) of the 16-rank group: nine on ranks 1..8, eight on ranks 9..15."""

    from inference.high_tps.msa_v2.tp16.indexer_attention.interface import heads_of_rank

    if not 1 <= rank < TP16:
        raise ValueError("attention ranks of the 16-rank group are 1..15")
    start = sum(heads_of_rank(r) for r in range(1, rank))
    return range(start, start + heads_of_rank(rank))


def heads_of_rank_tp8(rank: int) -> range:
    """Query heads of rank ``rank`` of the 8-rank group (16 per rank)."""

    if not 0 <= rank < TP8:
        raise ValueError("ranks of the 8-rank group are 0..7")
    per = QUERY_HEADS // TP8
    return range(per * rank, per * (rank + 1))


def _same(a: torch.Tensor, b: torch.Tensor, name: str) -> torch.Tensor:
    if a.shape != b.shape or not torch.equal(a, b):
        raise ValueError(f"{name} differs between the two 16-rank shards; it must be replicated")
    return a


def merge_gate_up(a: torch.Tensor, b: torch.Tensor, dim: int) -> torch.Tensor:
    """``[gate a; up a]`` and ``[gate b; up b]`` along ``dim`` -> ``[gate a; gate b; up a; up b]``."""

    if a.shape != b.shape or a.shape[dim] % 2:
        raise ValueError("gate_up halves must match and split in two")
    half = a.shape[dim] // 2
    ga, ua = a.narrow(dim, 0, half), a.narrow(dim, half, half)
    gb, ub = b.narrow(dim, 0, half), b.narrow(dim, half, half)
    return torch.cat([ga, gb, ua, ub], dim=dim)


def _down_input_global(shards: Iterable[dict[str, torch.Tensor]]) -> torch.Tensor | None:
    scale = None
    for shard in shards:
        other = shard.get("down_input_global")
        if other is not None:
            scale = other if scale is None else _same(scale, other, "down_input_global")
    return scale


def merge_routed(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The NVFP4 routed experts of one layer for ranks ``2 r`` (``a``) and ``2 r + 1`` (``b``) merged for rank ``r``
    (``gate_up [E, 2F, K]``, ``gate_up_scales``, ``down [E, H, F']``, ``down_scales``, the global scales)."""

    out = {"gate_up": merge_gate_up(a["gate_up"], b["gate_up"], 1), "gate_up_scales": merge_gate_up(a["gate_up_scales"], b["gate_up_scales"], 1),
           "down": torch.cat([a["down"], b["down"]], dim=2), "down_scales": torch.cat([a["down_scales"], b["down_scales"]], dim=2)}
    for name in _NVMOE_GLOBAL:
        if name in a:
            out[name] = _same(a[name], b[name], name)
    scale = _down_input_global((a, b))
    if scale is not None:
        out["down_input_global"] = scale
    return out


def merge_shared(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The ``moe.*`` tensors of ``rankRR`` (norm, router, bias, the MXFP8 shared expert) merged for the pair."""

    out = {name: _same(a[name], b[name], name) for name in _MOE_REPLICATED if name in a}
    out["sh_gate_up"] = merge_gate_up(a["sh_gate_up"], b["sh_gate_up"], 0)
    out["sh_gate_up_scales"] = merge_gate_up(a["sh_gate_up_scales"], b["sh_gate_up_scales"], 0)
    out["sh_down"] = torch.cat([a["sh_down"], b["sh_down"]], dim=1)
    out["sh_down_scales"] = torch.cat([a["sh_down_scales"], b["sh_down_scales"]], dim=1)
    return out


def merge_dense(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The dense-FFN pieces (``dmoe_rankRR``: ``gate_up [n, 2F, H]``, ``down [n, H, F]`` and scales) merged for the pair."""

    return {"norm_weight": _same(a["norm_weight"], b["norm_weight"], "norm_weight"),
            "gate_up": merge_gate_up(a["gate_up"], b["gate_up"], 1), "gate_up_scales": merge_gate_up(a["gate_up_scales"], b["gate_up_scales"], 1),
            "down": torch.cat([a["down"], b["down"]], dim=2), "down_scales": torch.cat([a["down_scales"], b["down_scales"]], dim=2)}


def merge_head(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """``head/rankRR``: the lm_head rows of the pair, the final norm replicated."""

    return {"lm_head_shard": torch.cat([a["lm_head_shard"], b["lm_head_shard"]], dim=0),
            "norm_gamma": _same(a["norm_gamma"], b["norm_gamma"], "norm_gamma")}


def assemble_attention(shards: dict[int, dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """The attention tensors of all 128 heads from the ``ia.*`` tensors of the 16-rank group's ranks 1..15 (``shards[rank]``):
    ``wq`` / ``wq_scales`` rows and ``wo`` / ``wo_scales`` columns in head order; the replicated tensors from rank 1."""

    if sorted(shards) != list(range(1, TP16)):
        raise ValueError("the attention tensors of ranks 1..15 are required")
    order = sorted(shards, key=lambda rank: heads_of_rank_tp16(rank).start)
    full = {name: shards[1][name] for name in ("wk", "wk_scales", "q_gamma", "k_gamma")}
    for rank in order[1:]:
        for name in ("wk", "wk_scales", "q_gamma", "k_gamma"):
            _same(full[name], shards[rank][name], name)
    for name in ("wq", "wq_scales"):
        full[name] = torch.cat([shards[rank][name] for rank in order], dim=0)
    for name in ("wo", "wo_scales"):
        full[name] = torch.cat([shards[rank][name] for rank in order], dim=1)
    for rank in order:
        heads = len(heads_of_rank_tp16(rank))
        if shards[rank]["wq"].shape[0] * QUERY_HEADS != full["wq"].shape[0] * heads:
            raise ValueError(f"rank {rank} holds {shards[rank]['wq'].shape[0]} wq rows for {heads} heads")
    return full


def cut_attention(full: dict[str, torch.Tensor], rank: int) -> dict[str, torch.Tensor]:
    """The attention tensors of rank ``rank`` of the 8-rank group out of the 128-head tensors (:func:`assemble_attention`)."""

    heads = heads_of_rank_tp8(rank)
    out = {name: full[name] for name in ("wk", "wk_scales", "q_gamma", "k_gamma")}
    for name in ("wq", "wq_scales"):
        per_head = full[name].shape[0] // QUERY_HEADS
        out[name] = full[name][heads.start * per_head:heads.stop * per_head].contiguous()
    for name in ("wo", "wo_scales"):
        per_head = full[name].shape[1] // QUERY_HEADS
        out[name] = full[name][:, heads.start * per_head:heads.stop * per_head].contiguous()
    return out


def cut_index(rank0: dict[str, torch.Tensor], rank: int) -> dict[str, torch.Tensor]:
    """The index tensors of rank ``rank`` of the 8-rank group (index heads ``2 r``, ``2 r + 1``) out of the 16-rank group's
    rank 0 tensors (all 16 index heads)."""

    if not 0 <= rank < TP8:
        raise ValueError("ranks of the 8-rank group are 0..7")
    per = INDEX_HEADS // TP8
    out = {name: rank0[name] for name in ("idx_wk", "idx_wk_scales", "idx_q_gamma", "idx_k_gamma", "idx_compress_query")}
    for name in ("idx_wq", "idx_wq_scales"):
        per_head = rank0[name].shape[0] // INDEX_HEADS
        out[name] = rank0[name][per * rank * per_head:per * (rank + 1) * per_head].contiguous()
    return out


def convert_layer_ia(shards16: dict[int, dict[str, torch.Tensor]]) -> dict[int, dict[str, torch.Tensor]]:
    """The ``ia.*`` tensors of every rank of the 8-rank group from those of every rank of the 16-rank group."""

    full = assemble_attention({rank: shards16[rank] for rank in range(1, TP16)})
    gamma = shards16[0]["input_gamma"]
    for rank in range(1, TP16):
        _same(gamma, shards16[rank]["input_gamma"], "input_gamma")
    return {rank: {"input_gamma": gamma, **cut_attention(full, rank), **cut_index(shards16[0], rank)} for rank in range(TP8)}


# -- directories --------------------------------------------------------------------------------------------------------
def _read(path: Path, prefix: str = "") -> dict[str, torch.Tensor]:
    from safetensors.torch import load_file

    tensors = load_file(str(path))
    return {key[len(prefix):]: value for key, value in tensors.items() if key.startswith(prefix)}


def _write(path: Path, tensors: dict[str, torch.Tensor], prefix: str = "") -> None:
    from safetensors.torch import save_file

    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({prefix + key: value.contiguous() for key, value in tensors.items()}, str(path))


def convert_layer(src: Path, dst: Path, layer: int, dense: bool) -> None:
    """One layer directory: ``rankRR`` (``ia.*`` and, for a sparse layer, ``moe.*``), ``nvmoe_rankRR`` or ``dmoe_rankRR``."""

    layer_dir, out_dir = src / f"layer{layer:02d}", dst / f"layer{layer:02d}"
    ia16 = {rank: _read(layer_dir / f"rank{rank:02d}.safetensors", "ia.") for rank in range(TP16)}
    ia8 = convert_layer_ia(ia16)
    # Read only the replicated scale before writing any ranks. A checkpoint may store a single copy.
    scale = None
    if not dense:
        scale = _down_input_global(
            read_tensors(layer_dir / f"nvmoe_rank{r:02d}.safetensors", torch.device("cpu"), "moe.", ("down_input_global",))
            for r in range(TP16)
        )
    for rank in range(TP8):
        a, b = 2 * rank, 2 * rank + 1
        tensors = {"ia." + k: v for k, v in ia8[rank].items()}
        if dense:
            pieces = merge_dense(_read(layer_dir / f"dmoe_rank{a:02d}.safetensors"), _read(layer_dir / f"dmoe_rank{b:02d}.safetensors"))
            _write(out_dir / f"dmoe_rank{rank:02d}.safetensors", pieces)
        else:
            shared = merge_shared(_read(layer_dir / f"rank{a:02d}.safetensors", "moe."), _read(layer_dir / f"rank{b:02d}.safetensors", "moe."))
            tensors.update({"moe." + k: v for k, v in shared.items()})
            routed = merge_routed(_read(layer_dir / f"nvmoe_rank{a:02d}.safetensors", "moe."),
                                  _read(layer_dir / f"nvmoe_rank{b:02d}.safetensors", "moe."))
            if scale is not None:
                routed["down_input_global"] = scale
            _write(out_dir / f"nvmoe_rank{rank:02d}.safetensors", routed, "moe.")
        _write(out_dir / f"rank{rank:02d}.safetensors", tensors)


def convert(src: str | Path, dst: str | Path, num_layers: int, dense_ffn_layers: tuple[int, ...]) -> None:
    """The whole preshard: every layer, the head shards and ``common.safetensors``."""

    src, dst = Path(src), Path(dst)
    for layer in range(num_layers):
        convert_layer(src, dst, layer, layer in dense_ffn_layers)
    for rank in range(TP8):
        head = merge_head(_read(src / "head" / f"rank{2 * rank:02d}.safetensors"), _read(src / "head" / f"rank{2 * rank + 1:02d}.safetensors"))
        _write(dst / "head" / f"rank{rank:02d}.safetensors", head)
    _write(dst / "common.safetensors", _read(src / "common.safetensors"))


def main(argv: list[str] | None = None) -> None:
    from inference.high_tps.msa_v2.runtime.config import ModelConfig

    parser = argparse.ArgumentParser(description="convert a 16-rank preshard of the target checkpoint into the 8-rank preshard")
    parser.add_argument("--src", required=True, help="the 16-rank preshard directory")
    parser.add_argument("--dst", required=True, help="the 8-rank preshard directory to write")
    parser.add_argument("--layers", type=int, default=ModelConfig().num_layers, help="layers to convert (default: the model's)")
    parser.add_argument("--dense-ffn-layers", type=int, nargs="*", default=list(ModelConfig().dense_ffn_layers),
                        help="layers whose FFN is dense (dmoe_rankRR files)")
    args = parser.parse_args(argv)
    convert(args.src, args.dst, args.layers, tuple(args.dense_ffn_layers))


__all__ = ["assemble_attention", "convert", "convert_layer", "convert_layer_ia", "cut_attention", "cut_index", "heads_of_rank_tp16",
           "heads_of_rank_tp8", "merge_dense", "merge_gate_up", "merge_head", "merge_routed", "merge_shared"]

if __name__ == "__main__":
    main()
