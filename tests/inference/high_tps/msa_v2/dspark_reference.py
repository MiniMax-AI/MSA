"""PyTorch tensor-parallel reference of the DSpark draft step, used by the draft-kernel tests (16 or 8 ranks).

The reference runs on every rank with the same tensor-parallel split as the kernels (the per-rank sizes below are those of
16 ranks; ``world_size`` scales them, 8 ranks holding twice as much):
- q_proj column-parallel (8 heads of 256 per rank); k_proj / v_proj replicated (one KV head);
- o_proj and down_proj row-parallel, with an FP32 all-reduce of the BF16 partials;
- gate / up column-parallel (1280 of the 20480 channels per rank);
- fc column-parallel (448 of the 7168 outputs per rank, all-gathered before hidden_norm);
- lm_head and markov_w2 vocab-parallel (12504 rows per rank; a greedy step is a world-wide (max, lowest id) exchange);
- the embedding, the norms and markov_w1 replicated.

Weights are the dequantized MXFP8 codes. The activations of the decoder-layer linears and of the context K / V projection are
fake-quantized to MXFP8. Norms are Gemma RMSNorms (applied as ``1 + w``). The MLP is SwiGLU-OAI (alpha 1.702, limit 7).
Attention is softmax over the sliding window (every block row sees the context keys ``[P + 6 - 2047, P)`` and the block's own
7 keys).
"""

from __future__ import annotations

from typing import Mapping

import torch
import torch.distributed as dist

BF16 = torch.bfloat16
F32 = torch.float32
HIDDEN = 7168
HEAD_DIM = 256
ROTARY_DIM = 64
QUERY_HEADS = 128
FFN = 20480
VOCAB = 200064
Q_HEADS_PER_RANK = QUERY_HEADS // 16  # 8 (16 ranks); q_heads_per_rank(world_size) otherwise
FFN_PER_RANK = FFN // 16  # 1280
LAYERS = 5
ROWS = 7
FEATURES = 5
VOCAB_SHARD = VOCAB // 16  # 12504
SLIDING_WINDOW = 2048
CONTEXT_WINDOW = SLIDING_WINDOW - 1 - (ROWS - 1)  # 2041 context keys per block
RMS_EPS = 1e-6
SWIGLU_ALPHA = 1.702
SWIGLU_LIMIT = 7.0


def e8m0_exponent(amax: torch.Tensor) -> torch.Tensor:
    """Unbiased exponent e of the MXFP8 group scale 2^e: the smallest power of two that brings amax within 448."""

    bits = amax.to(F32).contiguous().view(torch.int32)
    e0 = ((bits >> 23) & 0xFF) - 135
    threshold = (((e0 + 135) << 23) | 0x600000).view(F32)
    e = e0 + (amax.to(F32) > threshold).to(torch.int32)
    return torch.clamp(e, min=-127)


def quantize_mxfp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``[N, K]`` -> (e4m3 codes as uint8 ``[N, K]``, UE8M0 codes ``[N, K / 32]``)."""

    n, k = x.shape
    xb = x.to(F32).reshape(n, k // 32, 32)
    e = e8m0_exponent(xb.abs().amax(dim=-1))
    q = (xb * torch.exp2(-e.to(F32))[..., None]).to(torch.float8_e4m3fn)
    return q.reshape(n, k).view(torch.uint8), (e + 127).to(torch.uint8)


def dequant_mxfp8(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """e4m3 codes ``[N, K]`` x UE8M0 codes ``[N, K / 32]`` -> BF16 (exact)."""

    n, k = codes.shape
    w = codes.view(torch.float8_e4m3fn).to(F32).view(n, k // 32, 32)
    return (w * torch.exp2(scales.to(F32) - 127.0)[..., None]).view(n, k).to(BF16)


def fake_quant_mxfp8(x: torch.Tensor) -> torch.Tensor:
    codes, scales = quantize_mxfp8(x.reshape(-1, x.shape[-1]))
    return dequant_mxfp8(codes, scales).view_as(x)


def linear(x: torch.Tensor, w: torch.Tensor, act_quant: bool = False) -> torch.Tensor:
    """``x @ w.T`` with FP32 accumulation and one BF16 rounding of the output."""

    if act_quant:
        x = fake_quant_mxfp8(x)
    return torch.nn.functional.linear(x.to(BF16), w.to(BF16))


def rmsnorm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    xf = x.to(F32)
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + RMS_EPS)
    return (xf * (1.0 + w.to(F32))).to(BF16)


def add_rmsnorm(x: torch.Tensor, residual: torch.Tensor, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Sum in FP32, the residual stored in BF16, the norm of the unrounded FP32 sum."""

    s = x.to(F32) + residual.to(F32)
    new_residual = s.to(BF16)
    s = s * torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + RMS_EPS)
    return (s * (1.0 + w.to(F32))).to(BF16), new_residual


def q_heads_per_rank(world_size: int) -> int:
    return QUERY_HEADS // world_size


def ffn_per_rank(world_size: int) -> int:
    return FFN // world_size


def vocab_shard(world_size: int) -> int:
    return VOCAB // world_size


def bf16_ulp(x: torch.Tensor) -> torch.Tensor:
    """One BF16 unit in the last place at |x| (the spacing of BF16 values around x)."""

    mag = x.abs().to(F32).clamp(min=2.0**-120)
    return torch.exp2(torch.floor(torch.log2(mag)) - 7.0)


class DSparkDraftReferenceTp16:
    """The reference draft of this rank: ``commit`` writes context K / V, ``backbone`` gives the final-normed rows,
    ``markov`` the greedy steps."""

    def __init__(
        self,
        weights: Mapping[str, torch.Tensor],
        *,
        rank: int,
        world_size: int,
        embed_table: torch.Tensor,
        lm_head_shard: torch.Tensor,
        rope: torch.Tensor,
        cache_capacity: int,
        mask_token_id: int,
        device: torch.device,
    ) -> None:
        self.rank, self.world_size, self.device = rank, world_size, device
        self.embed, self.lm_head, self.rope = embed_table, lm_head_shard, rope
        self.mask_token_id = mask_token_id
        self.q_heads, self.vocab_shard = q_heads_per_rank(world_size), vocab_shard(world_size)
        q0, q1 = rank * self.q_heads * HEAD_DIM, (rank + 1) * self.q_heads * HEAD_DIM
        f0, f1 = rank * ffn_per_rank(world_size), (rank + 1) * ffn_per_rank(world_size)

        def mx(name: str) -> torch.Tensor:
            return dequant_mxfp8(weights[name], weights[name + "_scale_inv"])

        self.layers = []
        for layer in range(LAYERS):
            p = f"layers.{layer}.decoder_layer."
            self.layers.append(
                {
                    "q": mx(p + "self_attn.q_proj.weight")[q0:q1],
                    "k": mx(p + "self_attn.k_proj.weight"),
                    "v": mx(p + "self_attn.v_proj.weight"),
                    "o": mx(p + "self_attn.o_proj.weight")[:, q0:q1],
                    "gate": mx(p + "mlp.gate_proj.weight")[f0:f1],
                    "up": mx(p + "mlp.up_proj.weight")[f0:f1],
                    "down": mx(p + "mlp.down_proj.weight")[:, f0:f1],
                    "input_norm": weights[p + "input_layernorm.weight"],
                    "post_norm": weights[p + "post_attention_layernorm.weight"],
                    "q_norm": weights[p + "self_attn.q_norm.weight"],
                    "k_norm": weights[p + "self_attn.k_norm.weight"],
                }
            )
        rows = HIDDEN // world_size
        self.fc = weights["fc.weight"][rank * rows : (rank + 1) * rows].to(BF16)
        self.hidden_norm = weights["hidden_norm.weight"]
        self.final_norm = weights["final_norm.weight"]
        self.w1 = weights["markov_head.markov_w1.weight"].to(BF16)
        self.w2 = weights["markov_head.markov_w2.weight"][rank * self.vocab_shard : (rank + 1) * self.vocab_shard].to(BF16)
        self.k_cache = [torch.zeros(cache_capacity, HEAD_DIM, dtype=BF16, device=device) for _ in range(LAYERS)]
        self.v_cache = [torch.zeros(cache_capacity, HEAD_DIM, dtype=BF16, device=device) for _ in range(LAYERS)]

    def _rope(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        half = ROTARY_DIM // 2
        cs = self.rope[positions]
        cos, sin = cs[:, None, :half], cs[:, None, half:]
        xf = x.to(F32)
        x1, x2, rest = xf[..., :half], xf[..., half : 2 * half], xf[..., 2 * half :]
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin, rest], dim=-1).to(BF16)

    @staticmethod
    def _head_norm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return rmsnorm(x, w)

    def _allreduce_bf16(self, part: torch.Tensor) -> torch.Tensor:
        t = part.to(F32)
        dist.all_reduce(t)
        return t.to(BF16)

    def context_kv(self, aux_rows: torch.Tensor, start: int) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Context K / V of the rows ``aux_rows`` (bf16 ``[n, 5, 7168]``, feature-major per row) at positions ``start ..``."""

        n = aux_rows.shape[0]
        part = linear(aux_rows.reshape(n, FEATURES * HIDDEN), self.fc)
        gathered = torch.empty(self.world_size, n, part.shape[1], dtype=BF16, device=self.device)
        dist.all_gather_into_tensor(gathered, part.contiguous())
        h = gathered.permute(1, 0, 2).reshape(n, HIDDEN)
        h = rmsnorm(h, self.hidden_norm)
        positions = torch.arange(start, start + n, device=self.device)
        ks, vs = [], []
        for w in self.layers:
            k = linear(h, w["k"], act_quant=True).view(n, 1, HEAD_DIM)
            v = linear(h, w["v"], act_quant=True)
            k = self._rope(self._head_norm(k, w["k_norm"]), positions)[:, 0]
            ks.append(k)
            vs.append(v)
        return ks, vs

    def commit(self, aux_rows: torch.Tensor, start: int) -> None:
        ks, vs = self.context_kv(aux_rows, start)
        n = aux_rows.shape[0]
        for layer in range(LAYERS):
            self.k_cache[layer][start : start + n] = ks[layer]
            self.v_cache[layer][start : start + n] = vs[layer]

    def backbone(
        self, anchor: int, past: int, k_cache: list[torch.Tensor] | None = None, v_cache: list[torch.Tensor] | None = None
    ) -> torch.Tensor:
        """The final-normed rows bf16 ``[7, 7168]`` of the draft at position ``past``; the context caches default to this
        reference's own."""

        k_cache = self.k_cache if k_cache is None else k_cache
        v_cache = self.v_cache if v_cache is None else v_cache
        dev = self.device
        ids = torch.full((ROWS,), self.mask_token_id, dtype=torch.long, device=dev)
        ids[0] = anchor
        q_pos = past + torch.arange(ROWS, device=dev)
        kpos = past - CONTEXT_WINDOW + torch.arange(CONTEXT_WINDOW, device=dev)
        kidx = kpos.clamp(min=0)
        valid = torch.cat([kpos >= 0, torch.ones(ROWS, dtype=torch.bool, device=dev)])
        bias = torch.where(valid, 0.0, float("-inf")).to(F32)
        h = self.embed[ids].to(BF16)
        residual = None
        for layer, w in enumerate(self.layers):
            if residual is None:
                residual, hn = h, rmsnorm(h, w["input_norm"])
            else:
                hn, residual = add_rmsnorm(h, residual, w["input_norm"])
            q = linear(hn, w["q"], act_quant=True).view(ROWS, self.q_heads, HEAD_DIM)
            k = linear(hn, w["k"], act_quant=True).view(ROWS, 1, HEAD_DIM)
            v = linear(hn, w["v"], act_quant=True).view(ROWS, 1, HEAD_DIM)
            q = self._rope(self._head_norm(q, w["q_norm"]), q_pos)
            k = self._rope(self._head_norm(k, w["k_norm"]), q_pos)
            kf = torch.cat([k_cache[layer].index_select(0, kidx), k[:, 0]]).to(F32)
            vf = torch.cat([v_cache[layer].index_select(0, kidx), v[:, 0]]).to(F32)
            s = torch.einsum("qhd,kd->hqk", q.to(F32), kf) * (HEAD_DIM**-0.5) + bias
            o = torch.einsum("hqk,kd->qhd", torch.softmax(s, dim=-1), vf).to(BF16)
            h = self._allreduce_bf16(linear(o.reshape(ROWS, -1), w["o"], act_quant=True))
            hn, residual = add_rmsnorm(h, residual, w["post_norm"])
            gate = linear(hn, w["gate"], act_quant=True).to(F32).clamp(max=SWIGLU_LIMIT)
            up = linear(hn, w["up"], act_quant=True).to(F32).clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT)
            act = (gate * torch.sigmoid(gate * SWIGLU_ALPHA) * (up + 1.0)).to(BF16)
            h = self._allreduce_bf16(linear(act, w["down"], act_quant=True))
        out, _ = add_rmsnorm(h, residual, self.final_norm)
        return out

    def markov(self, hidden: torch.Tensor, anchor: int, picks: torch.Tensor) -> dict[str, torch.Tensor]:
        """The 7 greedy markov steps on the final-normed rows ``hidden``.

        Step i conditions on ``prev = anchor`` (i = 0) or ``picks[i - 1]``, so a step can be checked against ``picks``
        even after an earlier near-tie. Per step this returns:
        - ``best`` / ``best_id``: the global maximum and its lowest id;
        - ``second``: the largest value of another id;
        - ``picked``: the value at ``picks[i]``.
        All values are FP32 of BF16-rounded step values, identical on every rank.
        """

        base = linear(hidden, self.lm_head)  # [7, vocab_shard], this rank's vocab rows
        off = self.rank * self.vocab_shard
        best, best_id, second, picked = [], [], [], []
        for i in range(ROWS):
            prev = anchor if i == 0 else int(picks[i - 1])
            bias = linear(self.w1[prev : prev + 1], self.w2)[0]
            step = (base[i].to(F32) + bias.to(F32)).to(BF16).to(F32)
            top = torch.topk(step, 2)
            local = torch.stack([top.values[0], top.indices[0].to(F32) + off, top.values[1]])
            rows = torch.empty(self.world_size, 3, dtype=F32, device=self.device)
            dist.all_gather_into_tensor(rows, local.view(1, 3))
            win = int(torch.argmax(rows[:, 0]))  # lowest rank (= lowest id) among equal maxima
            others = torch.cat([rows[:, 0][torch.arange(self.world_size, device=self.device) != win], rows[win, 2:3]])
            pick = int(picks[i])
            mine = torch.zeros(1, dtype=F32, device=self.device)
            if off <= pick < off + self.vocab_shard:
                mine[0] = step[pick - off]
            dist.all_reduce(mine)
            best.append(rows[win, 0])
            best_id.append(rows[win, 1])
            second.append(others.max())
            picked.append(mine[0])
        return {
            "best": torch.stack(best),
            "best_id": torch.stack(best_id).to(torch.long),
            "second": torch.stack(second),
            "picked": torch.stack(picked),
        }
