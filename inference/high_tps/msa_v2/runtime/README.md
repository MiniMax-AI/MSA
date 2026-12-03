# inference.high_tps.msa_v2.runtime

[简体中文](README.zh-CN.md)

Decode runtime for the M4 checkpoint on 16 SM103 (GB300) GPUs, or on one node of 8 SM103 (B300) GPUs, one process per GPU (`EngineConfig.world_size`, 16 by default). It supports two decode modes:

| mode | step | modules |
|---|---|---|
| `mtp` | DSpark speculative step: an eight-token verify step over every target layer accepts the longest matching draft prefix plus one target token; the draft then commits the accepted rows and drafts the next seven tokens | 16 ranks: `ia_moe_q8_stack`, `head_verify_q8` (`HeadVerifyDecodeTp16Wrapper`), `dspark_draft`; 8 ranks: the layer stack selected by `attention_parallel`, `head_verify_q8` (`HeadVerifyDecodeTp8Wrapper`), `dspark_draft_tp8` |
| `plain` | one target token per step (16 ranks only) | `ia_moe_q1_stack`, `head_draft_q1` |

Decoding is greedy. Every step is captured in CUDA graphs. The host writes control words between replays and reads the emitted tokens back once per burst of `burst_steps` steps; all cross-rank exchange happens inside the kernels.

On both group sizes, the MTP verify step passes the device word `past_verify[p]` as `past` and `max_context` as `past_max`.

For eight-rank MTP, `EngineConfig.attention_parallel` selects the per-layer cache layout. In a sharded cache, 16-token block `b` occupies local slot `b // 8` on rank `b % 8`. In the table, `L = EngineConfig.local_blocks`.

| Eight-rank mode | Attention K cache | Index K, scales and raw-key ring |
| --- | --- | --- |
| `"auto"` (default) or `"dcp8"` | Sharded by block, `[16 L, 1, 256]` per rank | Each rank holds its K shard `[L, 4, 64]`, its scale shard `[L, 4, 8]` and a full ring `[32, 128]` |
| [`"tp8"`](../tp8/ia_moe_q8_tp8/README.md) | Full K on each rank | Same as `"dcp8"` |
| [`"tp7_index1"`](../tp8/ia_moe_q8_tp7/README.md) | Full K on each of ranks 1–7 | Rank 0 alone holds the full index K, scales and ring |

All M4 High-TPS modules require CUDA Toolkit 13.4 or newer, including TP16 and every eight-rank mode. On 16 ranks, rank 0 holds the index caches and ring, and ranks 1–15 each hold a full attention K cache.

## Usage

Run under `torchrun` with `world_size` processes and an initialized NCCL process group; `weights_dir` is the preshard of the same group size:

```python
from inference.high_tps.msa_v2.runtime import DecodeEngine, EngineConfig, GenerationConfig, PreshardedWeights

world_size = 16  # or 8 on one 8 x B300 node (MTP mode only)
cfg = EngineConfig(mode="mtp", max_context=16384, world_size=world_size)
engine = DecodeEngine(cfg, rank, device)
engine.plan(PreshardedWeights(weights_dir, rank, device, cfg.model, draft_dir=draft_dir, world_size=world_size, index_rank=cfg.index_rank))  # collective
engine.capture()                                                                                                  # collective
out = engine.generate(prompt_ids, GenerationConfig(max_new_tokens=512, eos_token_ids=(200020,)))
out.token_ids, out.accept_lengths
engine.close()                                                                                                    # collective
```

- `EngineConfig`
  - `mode`: `"mtp"` or `"plain"`.
  - `max_context`: the largest position, prompt plus generated tokens.
  - `burst_steps`: decode steps between two host readbacks.
  - `model`: a `ModelConfig`; its defaults are the M4 model.
  - `world_size`: 16 (default) or 8; `"plain"` with 8 raises `ValueError`.
  - `index_rank` (16 ranks only, default 0): the process that serves the index of every layer. Process `r` serves logical rank `(r - index_rank) % 16` (0 is the index, 1..15 the attention heads); its caches and layer weights are those of its logical rank, and `PreshardedWeights(..., index_rank=)` reads the layer files of the logical rank.
- `GenerationConfig`
  - `max_new_tokens`: counts every generated token, including the one produced by the prefill.
  - `eos_token_ids`: up to 8 stop tokens.
  - `ignore_eos`.
  - `acceptance` (MTP mode only): an `AcceptancePolicy` whose `accept_length(step)` fixes how many rows the verify step of decode step `step` accepts (1 to 8; 0 keeps greedy acceptance). The emitted tokens are then the target model's predictions for those rows.
- `prefill(prompt)` returns the first generated token. `decode(gen)` yields one `Burst` (kept tokens and per-step accept lengths) per readback. `generate()` does both.
- One engine serves one mode. Planning both modes in one process does not fit in memory.

## Weights

`PreshardedWeights(weights_dir, rank, device, model, draft_dir=None, world_size=16, index_rank=0)` reads the preshard of the target checkpoint for one group (the shapes below are those of 16 ranks; on 8 ranks the expert slices are 640 columns, the lm_head shards 25008 rows, every rank carries the attention tensors of its 16 heads and the index tensors of its two index heads, and a dense-FFN layer is served as 4 experts instead of 384). `python -m inference.high_tps.msa_v2.runtime.preshard --src <16-rank dir> --dst <8-rank dir>` converts a 16-rank preshard into the 8-rank one (expert, shared-expert and dense slices of ranks `2 r`, `2 r + 1` merged; the attention heads re-cut 16 per rank; the index heads cut two per rank; lm_head shards concatenated):

| file | contents |
|---|---|
| `layerLL/rankRR.safetensors` | `ia.<name>`: the plan tensors of the attention half of layer `LL` for rank `RR` (indexer tensors on rank 0, attention tensors on ranks 1..15); `moe.<name>` (sparse layers): `norm_weight`, `router`, `bias` and the MXFP8 shared expert (`sh_gate_up`, `sh_gate_up_scales`, `sh_down`, `sh_down_scales`) of its MoE half |
| `layerLL/nvmoe_rankRR.safetensors` | sparse layers (every layer outside `ModelConfig.dense_ffn_layers`): the NVFP4 routed experts of layer `LL` for rank `RR`, byte slices of the checkpoint tensors at `[320 RR, 320 RR + 320)` of the intermediate dimension: `moe.gate_up` uint8 [384, 640, 3584] (rows `[gate slice; up slice]`) and `moe.down` uint8 [384, 7168, 160], two E2M1 codes per byte; their E4M3 block scales `moe.gate_up_scales` uint8 [384, 640, 448] and `moe.down_scales` uint8 [384, 7168, 20], one per 16 elements; `moe.gate_up_global` / `moe.down_global` FP32 [384], per expert the global scale of gate and up, and of down (replicated on every rank). The loader serves them as `gate_up_fp4`, `gate_up_fp4_scales`, `down_fp4`, `down_fp4_scales`, `gate_up_global`, `down_global`. On 16 ranks the file may also carry `moe.down_input_global` FP32 [384], per expert the checkpoint's static encode scale of the down-projection input (`w2.input_global_scale`), served as `down_input_global`; when the key is absent the loader serves 16.0 for every expert and logs one warning |
| `layerLL/dmoe_rankRR.safetensors` | layers with a dense FFN (`ModelConfig.dense_ffn_layers`): `norm_weight` and the dense FFN as up to four expert-shaped pieces (`gate_up`, `gate_up_scales`, `down`, `down_scales`); the loader serves them as experts with routing bias 1 and router weights 0 |
| `head/rankRR.safetensors` | `lm_head_shard` (rows `[12504 RR, 12504 RR + 12504)`), `norm_gamma` |
| `common.safetensors` | `embed_table` |

A missing required `moe.*` key from the table raises `ValueError` naming the file. The reader also loads
`moe.down_input_global` (FP32, one FC2 input scale per expert) when present in `nvmoe_rankRR`. TP7 requires
this vector for NVFP4 layers. The converter copies it to every output rank and checks that source copies agree.

The tensor names and layouts follow the `plan()` contracts of the modules listed above (the NVFP4 tensors: [`ia_moe_q8_stack/README.md`](../tp16/ia_moe_q8_stack/README.md), "NVFP4 routed experts"). The MTP mode additionally needs the DSpark draft checkpoint (`draft_dir`: `config.json`, `model.safetensors.index.json` and its safetensors files). Any object with the methods of `WeightSource` can replace `PreshardedWeights`. Reading safetensors files needs the `runtime` extra.

## Constraints

- Each process owns its GPU exclusively while it runs.
- `plan()`, `capture()` and `close()` are collective. Every rank runs the same requests in the same order.
- `prompt + max_new_tokens` must fit in `max_context`.
- 8 ranks: one node of 8 SM103 (B300) GPUs connected by NVLink (CUDA IPC between them), each with at least 148 SMs.
- Both plain and MTP require the same `world_size` and `index_rank` in the engine and preshard reader. A mismatch raises `ValueError` before layer planning.
- Group size: in the MTP mode `DecodeEngine.plan()` raises `ValueError` before planning any module when `EngineConfig.world_size` differs from the size of the default process group or, for `PreshardedWeights`, from its `world_size`; every module's `plan()` checks the group size again.

## Validation

### TP16 decode with synthetic weights

Both tests generate their weights in memory. The plain decode test uses a four-layer target model. The MTP test uses a six-layer target and generates the DSpark draft weights as well. Each test compares the runtime’s output token by token with a host-driven reference using the same weights. Neither test requires a checkpoint or TP16 preshards.

On a host with 16 SM103 GPUs available exclusively for the run, execute these commands from the repository root, one at a time.

```bash
torchrun --standalone --nproc-per-node=16 -m pytest \
  tests/inference/high_tps/msa_v2/test_runtime_tp16.py --high-tps-perf -q

torchrun --standalone --nproc-per-node=16 -m pytest \
  tests/inference/high_tps/msa_v2/test_runtime_mtp_tp16.py --high-tps-perf -q
```

For a multi-node run, use the [distributed launch instructions](../../../../tests/inference/high_tps/msa_v2/README.md) with the same test paths and pytest options.

### TP8 and CPU tests

```bash
torchrun --standalone --nproc-per-node=8 -m pytest tests/inference/high_tps/msa_v2 -k runtime --high-tps-perf --high-tps-world 8 -q
pytest tests/inference/high_tps/msa_v2/test_runtime_weights.py -q
pytest tests/inference/high_tps/msa_v2/test_runtime_tp8.py tests/inference/high_tps/msa_v2/test_runtime_preshard_tp8.py -q
```

The two CPU test modules of the 8-rank group cover its configuration, cache layout, preshard reader and conversion, and the MTP step's plan and verify launches on stand-ins for the modules; `test_runtime_mtp_tp8.py` runs the MTP mode end to end on one node of 8 GPUs.

Throughput on real weights: `benchmarks/inference/high_tps/msa_v2/runtime/benchmark.py` (the job's world size selects the group).
