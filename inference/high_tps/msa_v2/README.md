# High-TPS Decode Package, TP16 and Eight-GPU Variants (Sparse-Layer Stacks, DSpark Drafts, Heads, Per-Layer Modules, Runtime)

## Source layout

- `tp16/`: bs=1, sixteen-GPU Q1/Q8 stacks, draft and per-layer kernels.
- `tp8/`: three independent CUDA source trees: `ia_moe_q8_dcp8` (DCP8 attention/indexer), `ia_moe_q8_tp8` (TP8 attention + DCP8 indexer), and `ia_moe_q8_tp7` (TP7 attention + rank-0 indexer with lookahead). All use TP8 MoE. The eight-rank draft lives here too, as do three multi-request trees (2 .. 64 requests per call): `ia_moe_q8_tp7_batch` (TP7 stack), `head_verify_q8_tp8_batch` (verify head) and `dspark_draft_tp8_batch` (draft), and `ia_moe_q8_tp7_paged` (the TP7 stack for one request on the multi-request stack's paged pools).
- `runtime/`, `head_verify_q8/`, `_build.py`: shared engine, verify head and build support.

Use the topology-qualified import paths below. Previous package imports remain aliases through 0.1.x, including `.interface`; they share the same module and class objects and contain no CUDA source copies.


[简体中文](README.zh-CN.md)

## Features

`inference.high_tps.msa_v2` provides decode modules and a runtime for the M4 model (batch 1, or 2 .. 64 requests for the multi-request modules; BF16 layer boundary; MXFP8 attention projections, dense FFN and shared expert; NVFP4 W4A4 routed experts in the sparse layers 4..67) in two topologies:

- **TP16** uses 16 SM103 (GB300) GPUs in one NVLink fabric. The modules under `tp16/` target this group. The runtime supports plain single-token decode and MTP.
- **Eight ranks** use 8 SM103 (B300) GPUs in one NVLink node. The modules under `tp8/` target this group. The runtime supports MTP and defaults to DCP8 + TP8, with attention K and index caches sharded by 16-token block and TP8 MoE.

Both topologies use `head_verify_q8`, through `HeadVerifyDecodeTp16Wrapper` and `HeadVerifyDecodeTp8Wrapper` respectively.

On the 8-rank group, [`ia_moe_q8_tp8`](tp8/ia_moe_q8_tp8/README.md) provides a replicated-K alternative: attention is TP8, indexer remains DCP8, and FFN/MoE remains TP8. Select it with `EngineConfig(attention_parallel="tp8")`; the default is unchanged.

The dedicated-indexer variant [`ia_moe_q8_tp7`](tp8/ia_moe_q8_tp7/README.md) uses `attention_parallel="tp7_index1"`: rank 0 indexes, ranks 1–7 attend, and all eight ranks execute MoE. Python scheduling and lookahead remain explicit; intermediate consumers read MoE packets directly.

The multi-request modules [`ia_moe_q8_tp7_batch`](tp8/ia_moe_q8_tp7_batch/README.md), [`head_verify_q8_tp8_batch`](tp8/head_verify_q8_tp8_batch/README.md) and [`dspark_draft_tp8_batch`](tp8/dspark_draft_tp8_batch/README.md) serve 2 .. 64 requests of eight rows per call on the same 8-rank group, with the request tables and the paged caches in device memory. The runtime does not use them; a step of one request uses the single-request modules, on the multi-request stack's pools [`ia_moe_q8_tp7_paged`](tp8/ia_moe_q8_tp7_paged/README.md).


Each module completes one call per rank with a single `run()` (one kernel launch, or a short fixed chain of dependent launches) and performs the cross-rank reduce-scatter / all-gather inside the kernels, without NCCL collectives. The served model, the sharding of both topologies, the decode steps and the module map are defined in [E2E_DEFINITIONS.md](E2E_DEFINITIONS.md).

Modules of the runtime's decode steps:

- `inference.high_tps.msa_v2.tp16.ia_moe_q8_stack` (16 ranks): consecutive sparse decoder layers for eight tokens in one call. For every layer it runs the indexer + attention half followed by the MoE half (NVFP4 routed experts in layers 4..67; layers 0..3 run their dense FFN as MXFP8 experts), carries the index-lookahead residual ring between the layers, and writes capture rows of the residual stream after the listed layers (the draft's feature rows). Every rank writes the complete last-layer `hidden_states`, `residual_out`, `output`, `route_ids` and `attn_out`.
- `inference.high_tps.msa_v2.tp8.ia_moe_q8_dcp8` (8 ranks): the same eight-token layer stack with the `run()` arguments of `ia_moe_q8_stack` (`past` as an int32 [1] device word). Every rank runs 16 query heads and 2 index heads of every layer; block `b` (16 tokens) of a layer's K and index caches lives on rank `b % 8` at local block slot `b // 8`; the top-128 block selection is computed over the blocks of every rank and merged to the same set on all ranks; the MoE half holds a 640-wide slice of the 5120-wide intermediate dimension per rank. Every rank writes the complete last-layer outputs.
- `inference.high_tps.msa_v2.tp16.ia_moe_q1_stack` (16 ranks): the same layer stack for one token (the plain decode step); tensors are [1, 7168].
- `inference.high_tps.msa_v2.tp16.dspark_draft` (16 ranks): the five-layer DSpark draft model.
  - `commit` writes the draft's context K / V from the target's feature rows.
  - `draft` produces the 7 draft ids after an anchor token: 7 block rows, attention over a 2048-key window, lm_head with a Markov correction.
  - `run_step` performs commit + draft from the verify step's device words and is CUDA-Graph capturable.
  - Every rank returns the same ids.
- `inference.high_tps.msa_v2.tp8.dspark_draft_tp8` (8 ranks): the same draft model and calls on 8 ranks (16 query heads, 2560 FFN channels and 25008 vocabulary rows per rank).
- `inference.high_tps.msa_v2.head_verify_q8`: the verify-step head, one class per group size (`HeadVerifyDecodeTp16Wrapper`: a 12504-row shard of the 200064-row `lm_head` per rank; `HeadVerifyDecodeTp8Wrapper`: a 25008-row shard). It applies the final Gemma RMSNorm to the eight rows, computes the BF16 logits against this rank's shard, merges the per-row argmax across the ranks into the global argmax, and runs the greedy accept chain against the draft tokens, with an optional device-word accept override. Every rank writes the complete `target_predict`, `accept_len`, `hidden_norm` and `top_logit`.
- `inference.high_tps.msa_v2.tp16.head_draft_q1` (16 ranks): the one-row head. It applies the final Gemma RMSNorm to the row of `x` selected by the device word `row_sel`, computes the BF16 logits against this rank's lm_head shard, and merges the argmax across the ranks into the global argmax. Every rank writes the complete `token`, `hidden_norm` and `top_logit`.

Per-layer modules (16 ranks):

- `inference.high_tps.msa_v2.tp16.indexer_attention`: the sparse-attention half of one layer for eight tokens.
  - Rank 0 is the indexer: 16 index heads, a compressed NVFP4 index cache of four centroid rows per 16-token block with a BF16 [32, 128] ring, exact top-128 block selection, and an optional separate lookahead input.
  - Ranks 1..15 run sparse attention: E4M3 K cache append, attention over the selected blocks, MXFP8 o_proj.
  - Every rank writes the complete `attn_out` and `residual_out`.
- `inference.high_tps.msa_v2.tp16.indexer_attention_q1`: the single-token form of the same half, with the same weight contract; tensors are [1, 7168].
- `inference.high_tps.msa_v2.tp16.moe_mxfp8_q8`: the MXFP8 form of the MoE half of a sparse layer (the layer-by-layer form of layers 0..3, whose dense FFN runs as MXFP8 experts; see [E2E_DEFINITIONS.md](E2E_DEFINITIONS.md), section 1.2): Gemma RMSNorm, BF16 router + bias, sigmoid top-4 routing, MXFP8 routed experts and the MXFP8 shared expert (rank-local 320-wide slices of the 5120-wide intermediate dimension). Every rank writes the complete `hidden_states`, `residual_out`, `output` and `route_ids`.
- `inference.high_tps.msa_v2.tp16.moe_mxfp8_q1`: the single-token form of the same MoE half; tensors are [1, 7168] and `route_ids` [1, 4].
- `inference.high_tps.msa_v2.tp16.dense_attention_q8` / `dense_attention_q1`: the attention half of a dense-attention layer, for eight tokens / one token: eight query heads per rank, the replicated single K / V head, E4M3 K and V caches, dense causal attention, MXFP8 o_proj.
- `inference.high_tps.msa_v2.tp16.dense_mlp_q8` / `dense_mlp_q1`: the MLP half of a dense layer, for eight tokens / one token: Gemma RMSNorm, the MXFP8 gate / up and down projections of this rank's 896-wide slice of a 14336-wide intermediate dimension, SwiGLU.
- `inference.high_tps.msa_v2.tp16.nextn_glue_q8` / `nextn_glue_q1`: the NextN glue for eight rows / one row: the embedding rows of the ids (zero at position 0), the two Gemma RMSNorms, the eh_proj projection over this rank's 448 output rows, and the all-gather. Every rank writes the complete `h`.

Runtime:

- `inference.high_tps.msa_v2.runtime`: `DecodeEngine` with `EngineConfig`, `GenerationConfig`, `AcceptancePolicy` and `PreshardedWeights`.
  - `EngineConfig.world_size` (16 or 8) selects the group. It loads pre-sharded weights of that group, builds the yarn RoPE table, the caches and the device step control, and captures the step graphs.
  - It runs greedy generation in two modes: `mtp`, a device-resident verify / draft loop (16 ranks: `ia_moe_q8_stack` + `HeadVerifyDecodeTp16Wrapper` + `dspark_draft`; 8 ranks: `ia_moe_q8_dcp8` + `HeadVerifyDecodeTp8Wrapper` + `dspark_draft_tp8`), and `plain` (16 ranks only: `ia_moe_q1_stack` + `head_draft_q1`).
  - The emitted ids are read back once per burst of steps.

The runtime's steps use the stacks, the drafts and the two heads. The per-layer sparse modules are the layer-by-layer form of the 16-rank stacks: `indexer_attention` / `indexer_attention_q1` for the attention half of every layer, `moe_mxfp8_q8` / `moe_mxfp8_q1` for the MoE half of a layer with MXFP8 routed experts (layers 0..3 of the served model); the NVFP4 routed experts of layers 4..67 have no per-layer module. The dense-attention, dense-MLP and NextN-glue modules are not used by the runtime (see [E2E_DEFINITIONS.md](E2E_DEFINITIONS.md), section 3.3). The outputs of every module are bit-identical on all ranks.

## Installation and Dependencies

- PyTorch (with CUDA and the NCCL backend) and an initialized default `torch.distributed` process group of world size 16 (TP16) or 8 (DCP8 + TP8).
- All modules require CUDA Toolkit 13.4 or newer and target `sm_103a` for JIT compilation.
- TP16: 16 SM103 (GB300) GPUs in one NVLink fabric (IMEX) domain, each exposing at least 152 SMs; the `nvidia-imex` daemon healthy on every node with the same node list.
- DCP8 + TP8: 8 SM103 (B300) GPUs of one node connected by NVLink, the peer memory mapped through CUDA IPC (no IMEX fabric), each exposing at least 148 SMs (`ia_moe_q8_dcp8` and `HeadVerifyDecodeTp8Wrapper`; `dspark_draft_tp8` alone needs at least 143). Their `plan()` raises on every rank when a rank's device has fewer SMs.
- The runtime reads `safetensors` files (`pip install .[runtime]`).
- No other install step: the repository only has to be importable from its root; `import inference.high_tps.msa_v2` compiles nothing. The extensions are JIT-compiled on the first `plan()`; the cache directory is `TORCH_EXTENSIONS_DIR` or `~/.cache/torch_extensions/minimax_msa/`.

## Public API

| Module | Class | Methods | Documentation |
| --- | --- | --- | --- |
| `inference.high_tps.msa_v2.tp16.ia_moe_q8_stack` | `IaMoeStackDecodeTp16Wrapper` | `plan(...)` / `run(...)` / `close()` | [ia_moe_q8_stack/README.md](tp16/ia_moe_q8_stack/README.md) |
| `inference.high_tps.msa_v2.tp8.ia_moe_q8_dcp8` | `IaMoeStackDecodeTp8Wrapper` | `plan(...)` / `run(...)` / `close()` | [ia_moe_q8_dcp8/README.md](tp8/ia_moe_q8_dcp8/README.md) |
| `inference.high_tps.msa_v2.tp16.ia_moe_q1_stack` | `IaMoeStackDecodeQ1Tp16Wrapper` | `plan(...)` / `run(...)` / `close()` | [ia_moe_q1_stack/README.md](tp16/ia_moe_q1_stack/README.md) |
| `inference.high_tps.msa_v2.tp16.dspark_draft` | `DSparkDraftDecodeTp16Wrapper` | `plan(...)` / `reset()` / `commit(...)` / `draft(...)` / `bind_step(...)` / `run_step(...)` / `close()` | [dspark_draft/README.md](tp16/dspark_draft/README.md) |
| `inference.high_tps.msa_v2.tp8.dspark_draft_tp8` | `DSparkDraftDecodeTp8Wrapper` | `plan(...)` / `reset()` / `commit(...)` / `draft(...)` / `bind_step(...)` / `run_step(...)` / `close()` | [dspark_draft_tp8/README.md](tp8/dspark_draft_tp8/README.md) |
| `inference.high_tps.msa_v2.head_verify_q8` | `HeadVerifyDecodeTp16Wrapper` (16 ranks), `HeadVerifyDecodeTp8Wrapper` (8 ranks) | `plan(...)` / `run(...)` / `close()` | [head_verify_q8/README.md](head_verify_q8/README.md) |
| `inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_batch` | `IaMoeStackTp7BatchWrapper` (`BatchRequests`) | `plan(...)` / `run(...)` / `close()` | [ia_moe_q8_tp7_batch/README.md](tp8/ia_moe_q8_tp7_batch/README.md) |
| `inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_paged` | `IaMoeStackTp7PagedWrapper` (`BatchRequests`) | `plan(...)` / `run(...)` / `close()` | [ia_moe_q8_tp7_paged/README.md](tp8/ia_moe_q8_tp7_paged/README.md) |
| `inference.high_tps.msa_v2.tp8.head_verify_q8_tp8_batch` | `HeadVerifyDecodeTp8BatchWrapper` | `plan(...)` / `run(...)` / `close()` | [head_verify_q8_tp8_batch/README.md](tp8/head_verify_q8_tp8_batch/README.md) |
| `inference.high_tps.msa_v2.tp8.dspark_draft_tp8_batch` | `DSparkDraftDecodeTp8BatchWrapper` | `plan(...)` / `reset()` / `commit(...)` / `draft(...)` / `bind_step(...)` / `run_step(...)` / `close()` | [dspark_draft_tp8_batch/README.md](tp8/dspark_draft_tp8_batch/README.md) |
| `inference.high_tps.msa_v2.tp16.head_draft_q1` | `HeadDraftDecodeTp16Wrapper` | `plan(...)` / `run(...)` / `close()` | [head_draft_q1/README.md](tp16/head_draft_q1/README.md) |
| `inference.high_tps.msa_v2.tp16.indexer_attention` | `IndexerAttentionDecodeTp16Wrapper` | `plan(...)` / `run(...)` / `close()` | [indexer_attention/README.md](tp16/indexer_attention/README.md) |
| `inference.high_tps.msa_v2.tp16.indexer_attention_q1` | `IndexerAttentionDraftDecodeTp16Wrapper` | `plan(...)` / `run(...)` / `close()` | [indexer_attention_q1/README.md](tp16/indexer_attention_q1/README.md) |
| `inference.high_tps.msa_v2.tp16.moe_mxfp8_q8` | `MoeMxfp8DecodeTp16Wrapper` | `plan(...)` / `run(...)` / `close()` | [moe_mxfp8_q8/README.md](tp16/moe_mxfp8_q8/README.md) |
| `inference.high_tps.msa_v2.tp16.moe_mxfp8_q1` | `MoeMxfp8DraftDecodeTp16Wrapper` | `plan(...)` / `run(...)` / `close()` | [moe_mxfp8_q1/README.md](tp16/moe_mxfp8_q1/README.md) |
| `inference.high_tps.msa_v2.tp16.dense_attention_q8` | `DenseAttentionDecodeTp16Wrapper` | `plan(...)` / `run(...)` / `close()` | [dense_attention_q8/README.md](tp16/dense_attention_q8/README.md) |
| `inference.high_tps.msa_v2.tp16.dense_attention_q1` | `DenseAttentionDecodeQ1Tp16Wrapper` | `plan(...)` / `run(...)` / `close()` | [dense_attention_q1/README.md](tp16/dense_attention_q1/README.md) |
| `inference.high_tps.msa_v2.tp16.dense_mlp_q8` | `DenseMlpDecodeTp16Wrapper` | `plan(...)` / `run(...)` / `close()` | [dense_mlp_q8/README.md](tp16/dense_mlp_q8/README.md) |
| `inference.high_tps.msa_v2.tp16.dense_mlp_q1` | `DenseMlpDecodeQ1Tp16Wrapper` | `plan(...)` / `run(...)` / `close()` | [dense_mlp_q1/README.md](tp16/dense_mlp_q1/README.md) |
| `inference.high_tps.msa_v2.tp16.nextn_glue_q8` | `NextnGlueDecodeTp16Wrapper` | `plan(...)` / `run(...)` / `close()` | [nextn_glue_q8/README.md](tp16/nextn_glue_q8/README.md) |
| `inference.high_tps.msa_v2.tp16.nextn_glue_q1` | `NextnGlueDraftDecodeTp16Wrapper` | `plan(...)` / `run(...)` / `close()` | [nextn_glue_q1/README.md](tp16/nextn_glue_q1/README.md) |
| `inference.high_tps.msa_v2.runtime` | `DecodeEngine` (`EngineConfig`, `GenerationConfig`, `AcceptancePolicy`, `PreshardedWeights`) | `plan(...)` / `capture()` / `prefill(...)` / `decode(...)` / `generate(...)` / `close()` | [runtime/README.md](runtime/README.md) |

All modules share one lifecycle:

- `plan()` is collective: it packs the weights, exchanges the cross-rank communication memory and synchronizes the GPU, so it must be called outside CUDA Graph capture.
- `run()` issues its launches on the current stream with no host-device synchronization. It allocates nothing when preallocated outputs are passed and is then CUDA-Graph capturable. `commit()`, `draft()` and `run_step()` of `dspark_draft` and `dspark_draft_tp8` follow the same rule; `bind_step()` binds the verify step's device words once, outside capture.
- `close()` is collective and idempotent.
- After any weight change (or a `cache_capacity` change for the modules with caches), call `close()` and `plan()` again.

`moe_mxfp8_q8.run()` is issued directly after `indexer_attention.run()` of the same layer on the same stream; its launch is a programmatic dependent of the attention launch (see [moe_mxfp8_q8/README.md](tp16/moe_mxfp8_q8/README.md)). `DecodeEngine.plan()` and `capture()` run once per process configuration (mode, weights, maximum context); `generate()` replays the captured graphs.

## Data Contract

Tensor dtypes, shapes and layouts are documented in the module READMEs of the Public API table.

The layer boundary is BF16 [8, 7168] ([1, 7168] for the single-token forms). The attention half's `attn_out` / `residual_out` are passed directly as the two positional arguments of the MoE (or dense MLP) half of the same token count; the stacks carry this boundary internally from layer to layer.

Fixed geometry:

- Common: H = 7168, world = 16 (TP16) or 8 (DCP8 + TP8). The per-rank values below are those of 16 ranks; the 8-rank values are listed in the last item.
- Sparse attention: D = 256, V = 192, 64 RoPE dims, 16-token blocks, TopK = 128 blocks, 16 index heads of dimension 128.
- MoE: E = 384, top-4, F = 5120 (320 per rank) for the routed and the shared expert; scale blocks of 16 for the NVFP4 routed experts (448 along the 7168-wide hidden dimension, 20 along the rank's 320-wide slice) and groups of 32 for the MXFP8 experts and the shared expert (224 along the hidden dimension, 10 along the slice).
- Heads: V = 200064 (12504 rows per rank).
- DSpark draft:
  - 5 layers and 7 block rows;
  - 8 query heads of 256 per rank and one replicated KV head;
  - FFN 20480 (1280 per rank) and a 2048-key window;
  - `fc` [448, 35840] and `markov_w2` [12504, 256] per rank;
  - shared with the target: the embedding table, the lm_head shard and the RoPE table.
- Dense attention: V = 256, eight query heads per rank and one replicated K / V head.
- Dense MLP: F = 14336 (896 per rank).
- NextN glue: K = 14336 (448 output rows of eh_proj per rank), reading a replicated embedding table of any row count.
- 8 ranks (DCP8 + TP8):
  - sparse attention: 16 query heads and 2 index heads per rank; block `b` of the K and index caches at local block slot `b // 8` of rank `b % 8`;
  - MoE: F = 640 per rank (40 NVFP4 scale blocks and 20 MXFP8 groups along the rank's slice);
  - heads: 25008 rows per rank;
  - DSpark draft: 16 query heads, FFN 2560, `fc` [896, 35840] and `markov_w2` [25008, 256] per rank.

The model configuration behind these values is listed in [E2E_DEFINITIONS.md](E2E_DEFINITIONS.md).

## Support Scope

- Validated: 16 x GB300 (SM103, TP16, 4 nodes x 4 GPUs, IMEX fabric); 8 x B300 (SM103, 148 SMs, one node, CUDA IPC) for the DCP8 + TP8 form.
- Compiles for `sm_103a` only; there is no SM100 / B200 implementation and **B200 is not validated**.
- World size 16 or 8 and the geometry above. The 8-rank form is the MTP verify / draft path only (`ia_moe_q8_dcp8`, `HeadVerifyDecodeTp8Wrapper`, `dspark_draft_tp8`): the runtime runs the `mtp` mode on 8 ranks, and the single-token stack, the one-row head and the per-layer modules exist for 16 ranks only. Apart from the multi-request modules, other batch / token counts are not supported: the stacks and the sparse and dense halves exist in the 8-token and the 1-token form, the verify head in the 8-token form, the one-row head in the one-row form, and the NextN glue in the 8-row and the 1-row form.
- The runtime decodes one request at a time, greedy only. The multi-request modules (2 .. 64 requests of eight rows per call, 8 ranks) are validated on 8 x B300 and are not called by the runtime.

## Usage Example

The runtime (one process per GPU under `torchrun`, `torch.distributed` initialized with NCCL; `weights_dir` is the preshard of the same group size):

```python
from inference.high_tps.msa_v2.runtime import DecodeEngine, EngineConfig, GenerationConfig, PreshardedWeights

world_size = 16  # or 8 on one 8 x B300 node (MTP mode only)
cfg = EngineConfig(mode="mtp", max_context=16384, world_size=world_size)
engine = DecodeEngine(cfg, rank, device)
engine.plan(PreshardedWeights(weights_dir, rank, device, cfg.model, draft_dir=draft_dir, world_size=world_size))
engine.capture()
out = engine.generate(prompt_ids, GenerationConfig(max_new_tokens=512, eos_token_ids=(200020,)))
engine.close()
```

Per-layer modules (16 ranks, identical call order on all ranks):

```python
# sparse layer: the indexer + attention half, then the MoE half
attn = indexer_attention.run(x, residual, past=past, past_max=past_max, positions=positions, rope=rope,
                cache=cache if rank else None,
                idx_cache=idx_cache if rank == 0 else None,
                idx_cache_scales=idx_cache_scales if rank == 0 else None,
                idx_tail=idx_tail if rank == 0 else None,
                idx_force_begin=1, idx_force_end=9,
                attn_out=attn_out, residual_out=attn_residual)
moe_out = moe.run(attn.attn_out, attn.residual_out,
                  hidden_states=hidden, residual_out=res_out, output=layer_out, route_ids=ids)
# the next layer reads x = moe_out.hidden_states, residual = moe_out.residual_out

# after the last layer: the verify-step head reads the layer boundary and the draft tokens
head_out = head.run(moe_out.hidden_states, moe_out.residual_out, draft_tokens, accept_override,
                    target_predict=predict, accept_len=accept, hidden_norm=hnorm, top_logit=top)
```

The complete per-step sequences (nodes, graphs, prefill) are given in [E2E_DEFINITIONS.md](E2E_DEFINITIONS.md). Complete `plan()` examples are given in the module READMEs.

## Tests and Benchmark

The tests and how to run them are described in `tests/inference/high_tps/msa_v2/README.md`:

```bash
# 4 nodes x 4 GPUs: run the same command on every node (node-rank 0..3, node 0 is the rendezvous host)
torchrun --nnodes=4 --nproc-per-node=4 --node-rank=<0..3> \
  --rdzv-backend=c10d --rdzv-endpoint=<node0>:29500 \
  -m pytest tests/inference/high_tps/msa_v2 --high-tps-perf -q -s -p no:cacheprovider
# single host with 16 GPUs
torchrun --standalone --nproc-per-node=16 \
  -m pytest tests/inference/high_tps/msa_v2 --high-tps-perf -q -s -p no:cacheprovider
# one node of 8 GPUs: the 8-rank tests
torchrun --standalone --nproc-per-node=8 \
  -m pytest tests/inference/high_tps/msa_v2 -k tp8 --high-tps-perf --high-tps-world 8 -q -s -p no:cacheprovider
```

Runtime benchmark (the job's world size selects the group; `--weights` is the preshard of that group size):

```bash
# 4 nodes x 4 GPUs
torchrun --nnodes=4 --nproc-per-node=4 --node-rank=<0..3> \
  --rdzv-backend=c10d --rdzv-endpoint=<node0>:29500 \
  -m benchmarks.inference.high_tps.msa_v2.runtime.benchmark \
  --mode mtp --weights <preshard-dir> --draft <draft-dir> --prompts <prompts.json> \
  --max-new 512 --max-context 16384 [--accept-length 3.3] --out <result.json>
# one node of 8 GPUs
torchrun --standalone --nproc-per-node=8 \
  -m benchmarks.inference.high_tps.msa_v2.runtime.benchmark \
  --mode mtp --weights <8-rank-preshard-dir> --draft <draft-dir> --prompts <prompts.json> \
  --max-new 512 --max-context 16384 [--accept-length 3.3] --out <result.json>
```
